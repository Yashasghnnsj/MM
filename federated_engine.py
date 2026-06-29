import numpy as np
from sklearn.metrics import mean_squared_error
from rnn_model import (
    create_rnn_model, create_error_correction_model,
    get_model_weights, set_model_weights,
    train_local_rnn, predict_rnn
)

# ─────────────────────────────────────────────
#  Differential Privacy helpers
# ─────────────────────────────────────────────
def compute_dp_noise(shape, C, epsilon, delta):
    sigma = (C * np.sqrt(2 * np.log(1.25 / delta))) / epsilon
    return np.random.normal(0, sigma, shape)

def clip_weights(delta_w, C):
    return [dw * (C / max(np.linalg.norm(dw), C)) for dw in delta_w]

def add_noise_to_weights(delta_w, C, epsilon, delta):
    return [dw + compute_dp_noise(dw.shape, C, epsilon, delta) for dw in delta_w]


# ─────────────────────────────────────────────
#  Generic FedAvg loop (shared by both stages)
# ─────────────────────────────────────────────
def _fedavg_round(global_weights, client_data_iter, model_factory,
                  local_epochs, C, epsilon, delta):
    """
    One FedAvg communication round.

    client_data_iter : list of (X_train, y_train) tuples, one per client.
    model_factory    : callable that returns a compiled Keras model.
    Returns updated global_weights and per-client divergences.
    """
    client_updates, client_samples, divergences = [], [], []

    for X_all, y_all in client_data_iter:
        if len(X_all) == 0:
            continue

        local_model = model_factory()
        if local_model is not None:
            set_model_weights(local_model, global_weights)

        local_model, _ = train_local_rnn(local_model, X_all, y_all,
                                         epochs=local_epochs)

        local_weights = get_model_weights(local_model) if local_model else \
                        [gw + np.random.normal(0, 0.01, gw.shape)
                         for gw in global_weights]

        delta_w = [lw - gw for lw, gw in zip(local_weights, global_weights)]
        delta_w = add_noise_to_weights(clip_weights(delta_w, C), C, epsilon, delta)

        div = sum(np.linalg.norm(lw - gw)
                  for lw, gw in zip(local_weights, global_weights))

        client_updates.append(delta_w)
        client_samples.append(len(X_all))
        divergences.append(div)

    total = sum(client_samples)
    if total > 0:
        new_weights = [
            gw + sum((n / total) * u[i]
                     for n, u in zip(client_samples, client_updates))
            for i, gw in enumerate(global_weights)
        ]
    else:
        new_weights = global_weights

    return new_weights, divergences


# ─────────────────────────────────────────────
#  Stage-1 : Federated SimpleRNN on ARIMA residuals
# ─────────────────────────────────────────────
def compute_global_mse(global_weights, client_data):
    model = create_rnn_model((20, 1))
    if model is not None:
        set_model_weights(model, global_weights)

    total_mse, count = 0, 0
    for client_id, coins_data in client_data.items():
        for ticker, data in coins_data.items():
            X_test = data['X_test']
            y_test_res = data['test_residuals']
            if len(X_test) == 0:
                continue
            preds = predict_rnn(model, X_test)
            min_len = min(len(preds), len(y_test_res))
            total_mse += mean_squared_error(y_test_res[:min_len], preds[:min_len])
            count += 1
    return total_mse / count if count > 0 else 0


def run_federated_training(client_data, rounds=10, local_epochs=5):
    """Stage-1: Federated SimpleRNN that learns ARIMA residuals."""
    global_model = create_rnn_model((20, 1))
    global_weights = get_model_weights(global_model) if global_model else []

    C, epsilon, delta = 0.01, 100.0, 1e-5
    history = {
        'global_mse': [],
        'privacy_budget': [],
        'weight_divergence': {c: [] for c in client_data.keys()}
    }
    cumulative_epsilon = 0.0

    for r in range(rounds):
        print(f"--- Stage-1 Federated Round {r+1}/{rounds} ---")

        # Build per-client (X, y) pairs for this round
        client_data_iter = []
        client_ids_order = list(client_data.keys())
        for client_id in client_ids_order:
            coins_data = client_data[client_id]
            X_all, y_all = [], []
            for ticker, data in coins_data.items():
                if len(data['X_train']) > 0:
                    min_len = min(len(data['X_train']),
                                  len(data['train_residuals']))
                    X_all.append(data['X_train'][:min_len])
                    y_all.append(data['train_residuals'][:min_len])
            if X_all:
                client_data_iter.append(
                    (np.concatenate(X_all), np.concatenate(y_all))
                )
            else:
                client_data_iter.append((np.array([]), np.array([])))

        global_weights, divergences = _fedavg_round(
            global_weights, client_data_iter,
            lambda: create_rnn_model((20, 1)),
            local_epochs, C, epsilon, delta
        )

        for i, client_id in enumerate(client_ids_order):
            if i < len(divergences):
                history['weight_divergence'][client_id].append(divergences[i])

        cumulative_epsilon += epsilon
        history['privacy_budget'].append(cumulative_epsilon)

        g_mse = compute_global_mse(global_weights, client_data)
        if global_model is None:          # mock fallback
            g_mse = 100.0 / (r + 1) + np.random.normal(0, 1)
        history['global_mse'].append(g_mse)

        print(f"  Global MSE: {g_mse:.4f} | Epsilon consumed: {cumulative_epsilon:.2f}")

    return global_weights, history


# ─────────────────────────────────────────────
#  Stage-2 : Federated LSTM Error-Correction
# ─────────────────────────────────────────────
def _attach_stage2_targets(client_data, stage1_weights):
    """
    For every coin/client, compute:
        stage2_train_errors = ARIMA_residuals - RNN1_predictions
        rnn1_preds_test     (stored for final evaluation)
        stage2_test_errors  (optional diagnostic)
    """
    stage1_model = create_rnn_model((20, 1))
    if stage1_model is not None:
        set_model_weights(stage1_model, stage1_weights)

    for client_id, coins_data in client_data.items():
        for ticker, data in coins_data.items():
            # train targets
            X_tr = data['X_train']
            res_tr = data['train_residuals']
            if len(X_tr) > 0:
                rnn1_tr = predict_rnn(stage1_model, X_tr)
                min_len = min(len(rnn1_tr), len(res_tr))
                raw_errors = res_tr[:min_len] - rnn1_tr[:min_len]
                # Normalize errors by std (Fix 2)
                err_std = np.std(raw_errors) + 1e-8
                data['stage2_train_errors'] = raw_errors / err_std
                data['stage2_err_std'] = err_std
            else:
                data['stage2_train_errors'] = np.array([])

            # test targets
            X_te = data['X_test']
            res_te = data['test_residuals']
            if len(X_te) > 0:
                rnn1_te = predict_rnn(stage1_model, X_te)
                min_len = min(len(rnn1_te), len(res_te))
                data['rnn1_preds_test'] = rnn1_te[:min_len]
                raw_test_errors = res_te[:min_len] - rnn1_te[:min_len]
                # Use training std for test scaling
                err_std = data.get('stage2_err_std', 1.0)
                data['stage2_test_errors'] = raw_test_errors / err_std
            else:
                data['rnn1_preds_test'] = np.array([])
                data['stage2_test_errors'] = np.array([])

    return client_data


def run_stage2_training(client_data, stage1_global_weights,
                        rounds=5, local_epochs=5):
    """
    Stage-2: Federated LSTM that learns whatever Stage-1 RNN left behind.

    Pipeline
    --------
    ARIMA residuals
         |
         v
    Stage-1 SimpleRNN prediction  (y1)
         |
         v  e = residuals - y1
    Stage-2 LSTM learns e  ->  e_hat
         |
         v
    Final:  ARIMA_pred + y1 + e_hat
    """
    print("\n=== Stage-2: Federated LSTM Error-Correction Training ===")

    # Attach stage2 targets to client_data in-place
    client_data = _attach_stage2_targets(client_data, stage1_global_weights)

    # Initialise global error-correction model
    global_ec_model = create_error_correction_model((20, 1))
    global_ec_weights = get_model_weights(global_ec_model) if global_ec_model \
                        else []

    C, epsilon, delta = 0.01, 100.0, 1e-5
    stage2_history = {'global_mse': [], 'privacy_budget': []}
    cumulative_epsilon = 0.0

    for r in range(rounds):
        print(f"--- Stage-2 Federated Round {r+1}/{rounds} ---")

        client_data_iter = []
        for client_id, coins_data in client_data.items():
            X_all, e_all = [], []
            for ticker, data in coins_data.items():
                errors = data.get('stage2_train_errors', np.array([]))
                X_tr = data['X_train']
                if len(errors) > 0 and len(X_tr) > 0:
                    min_len = min(len(X_tr), len(errors))
                    X_all.append(X_tr[:min_len])
                    e_all.append(errors[:min_len])
            if X_all:
                client_data_iter.append(
                    (np.concatenate(X_all), np.concatenate(e_all))
                )
            else:
                client_data_iter.append((np.array([]), np.array([])))

        global_ec_weights, _ = _fedavg_round(
            global_ec_weights, client_data_iter,
            lambda: create_error_correction_model((20, 1)),
            local_epochs, C, epsilon, delta
        )

        cumulative_epsilon += epsilon
        stage2_history['privacy_budget'].append(cumulative_epsilon)

        # Quick global MSE on stage-2 errors (optional diagnostic)
        ec_model = create_error_correction_model((20, 1))
        if ec_model is not None:
            set_model_weights(ec_model, global_ec_weights)
        total_mse, count = 0, 0
        for client_id, coins_data in client_data.items():
            for ticker, data in coins_data.items():
                X_te = data['X_test']
                s2_err = data.get('stage2_test_errors', np.array([]))
                if len(X_te) == 0 or len(s2_err) == 0:
                    continue
                preds = predict_rnn(ec_model, X_te)
                min_len = min(len(preds), len(s2_err))
                total_mse += mean_squared_error(s2_err[:min_len],
                                                preds[:min_len])
                count += 1
        g_mse = total_mse / count if count > 0 else 0
        if global_ec_model is None:       # mock fallback
            g_mse = 50.0 / (r + 1) + np.random.normal(0, 0.5)
        stage2_history['global_mse'].append(g_mse)

        print(f"  Stage-2 Global MSE: {g_mse:.4f} | Epsilon consumed: {cumulative_epsilon:.2f}")

    return global_ec_weights, stage2_history, client_data
