import os
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def load_results(results_path):
    """Load results from JSON file"""
    with open(results_path, 'r') as f:
        return json.load(f)

def generate_latex_table(results, output_path):
    """Generate LaTeX table from results"""
    table_data = []

    # Original model metrics
    orig = results['original_model']
    table_data.append({
        'Sparsity': 'Original',
        'Parameters': orig['model_size']['total_params'],
        'Size (MB)': orig['model_size']['model_size_mb'],
        'AbsRel': orig['depth_metrics']['abs_rel'],
        'SqRel': orig['depth_metrics']['sq_rel'],
        'RMSE': orig['depth_metrics']['rmse'],
        'A1': orig['depth_metrics']['a1'],
        'A2': orig['depth_metrics']['a2'],
        'A3': orig['depth_metrics']['a3'],
        'RAM (GB)': orig['performance']['system_info']['memory_used_gb'],
        'GPU (MB)': orig['performance']['gpu_info'].get('gpu_0', {}).get('memory_used_mb', 'N/A'),
        'FPS': orig['performance']['fps'],
        'Inference (ms)': orig['performance']['avg_inference_time_ms']
    })

    # Compressed models metrics
    for model_type, compressed_models in [('Sparse', results['sparse_compressed_models']), ('Channel', results['channel_compressed_models'])]:
        for sparsity_key, compressed_result in compressed_models.items():
            sparsity = float(sparsity_key.replace('%_sparsity', '')) / 100
            table_data.append({
                'Sparsity': f'{sparsity*100:.0f}%',
                'Parameters': compressed_result['model_size']['total_params'],
                'Size (MB)': compressed_result['model_size']['model_size_mb'],
                'AbsRel': compressed_result['depth_metrics']['abs_rel'],
                'SqRel': compressed_result['depth_metrics']['sq_rel'],
                'RMSE': compressed_result['depth_metrics']['rmse'],
                'A1': compressed_result['depth_metrics']['a1'],
                'A2': compressed_result['depth_metrics']['a2'],
                'A3': compressed_result['depth_metrics']['a3'],
                'RAM (GB)': compressed_result['performance']['system_info']['memory_used_gb'],
                'GPU (MB)': compressed_result['performance']['gpu_info'].get('gpu_0', {}).get('memory_used_mb', 'N/A'),
                'FPS': compressed_result['performance']['fps'],
                'Inference (ms)': compressed_result['performance']['avg_inference_time_ms']
            })

    # Convert to DataFrame
    df = pd.DataFrame(table_data)

    # Save as LaTeX
    with open(output_path, 'w') as f:
        f.write(df.to_latex(index=False, float_format="%.4f", longtable=True))
    print(f"LaTeX table saved to: {output_path}")

def generate_visualizations(results, output_dir):
    """Generate visualizations for metrics"""
    # Prepare data for visualization
    data = []
    for model_type, compressed_models in [('Sparse', results['sparse_compressed_models']), ('Channel', results['channel_compressed_models'])]:
        for sparsity_key, compressed_result in compressed_models.items():
            sparsity = float(sparsity_key.replace('%_sparsity', '')) / 100
            data.append({
                'Model Type': model_type,
                'Sparsity': sparsity * 100,
                'AbsRel': compressed_result['depth_metrics']['abs_rel'],
                'SqRel': compressed_result['depth_metrics']['sq_rel'],
                'RMSE': compressed_result['depth_metrics']['rmse'],
                'A1': compressed_result['depth_metrics']['a1'],
                'A2': compressed_result['depth_metrics']['a2'],
                'A3': compressed_result['depth_metrics']['a3'],
                'RAM (GB)': compressed_result['performance']['system_info']['memory_used_gb'],
                'GPU (MB)': compressed_result['performance']['gpu_info'].get('gpu_0', {}).get('memory_used_mb', None),
                'FPS': compressed_result['performance']['fps'],
                'Inference (ms)': compressed_result['performance']['avg_inference_time_ms'],
                'Size (MB)': compressed_result['model_size']['model_size_mb']
            })

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Generate plots for each metric
    metrics = ['AbsRel', 'SqRel', 'RMSE', 'A1', 'A2', 'A3', 'RAM (GB)', 'GPU (MB)', 'FPS', 'Inference (ms)', 'Size (MB)']
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Sparsity', y=metric, hue='Model Type', data=df)
        plt.title(f'{metric} Across Sparsity Levels')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f'{metric.replace(" ", "_").lower()}_comparison.png')
        plt.savefig(plot_path)
        plt.close()
        print(f"Visualization saved to: {plot_path}")

def main():
    results_path = 'results/true_compression_results.json'  # Path to results JSON file
    output_dir = 'visualizations'  # Directory to save visualizations and LaTeX table

    os.makedirs(output_dir, exist_ok=True)

    # Load results
    results = load_results(results_path)

    # Generate LaTeX table
    latex_path = os.path.join(output_dir, 'compression_results.tex')
    generate_latex_table(results, latex_path)

    # Generate visualizations
    generate_visualizations(results, output_dir)

if __name__ == '__main__':
    main()
