import warnings
warnings.filterwarnings("ignore")
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from data_utils import load_and_preprocess_data, partition_data
from arima_model import process_client_arima
from federated_engine import run_federated_training, run_stage2_training
from evaluate import evaluate_models
from visualize import generate_all_plots


def main():
    # 1. Data
    print("1. Loading and preprocessing data...")
    df = load_and_preprocess_data()
    print("   Partitioning across 5 clients...")
    client_data = partition_data(df)

    # 2. ARIMA
    print("\n2. Fitting local ARIMA models...")
    client_data = process_client_arima(client_data)

    # 3 & 4. Stage-1 Federated SimpleRNN
    print("\n3. & 4. Stage-1 -- Federated SimpleRNN (10 rounds, DP noise)...")
    stage1_weights, history = run_federated_training(
        client_data, rounds=10, local_epochs=5
    )

    # 5. Stage-2 Federated LSTM Error-Correction
    print("\n5. Stage-2 -- Federated LSTM Error-Correction (5 rounds)...")
    stage2_weights, stage2_history, client_data = run_stage2_training(
        client_data,
        stage1_global_weights=stage1_weights,
        rounds=5,
        local_epochs=5
    )

    # Merge stage-2 convergence into main history for plotting
    history['stage2_global_mse']    = stage2_history['global_mse']
    history['stage2_privacy_budget'] = stage2_history['privacy_budget']

    # 6. Evaluation
    print("\n6. Evaluating all models...")
    df_results = evaluate_models(
        client_data,
        global_weights=stage1_weights,
        stage2_weights=stage2_weights
    )

    print("\n--- Final MSE Comparison Table ---")
    print(df_results.to_string(index=False))
    os.makedirs('outputs', exist_ok=True)
    df_results.to_csv('outputs/mse_table.csv', index=False)
    try:
        df_results.to_markdown('outputs/mse_table.md', index=False)
    except Exception:
        pass

    # 7. Plots
    print("\n7. Generating plots...")
    generate_all_plots(history, df_results)
    print("   Plots saved to 'outputs/'")

    print("\nSimulation complete.")


if __name__ == "__main__":
    main()
