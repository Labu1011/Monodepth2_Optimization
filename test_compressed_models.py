#!/usr/bin/env python3
"""
Test script for true compressed MonoDepth2 models
Validates that compressed models work correctly and show real performance improvements.
"""

import os
import torch
import numpy as np
import json
import argparse
import time
import psutil
import GPUtil
from monodepth2_model import load_monodepth2_model

class CompressedModelTester:
    """Test compressed models for functionality and performance"""
    
    def __init__(self):
        self.hardware_monitor = self._create_hardware_monitor()
    
    def _create_hardware_monitor(self):
        """Create hardware monitor"""
        class HardwareMonitor:
            def get_system_info(self):
                return {
                    'cpu_percent': psutil.cpu_percent(),
                    'memory_percent': psutil.virtual_memory().percent,
                    'memory_available_gb': psutil.virtual_memory().available / (1024**3),
                    'memory_used_gb': psutil.virtual_memory().used / (1024**3),
                    'memory_total_gb': psutil.virtual_memory().total / (1024**3)
                }
            
            def get_gpu_info(self):
                try:
                    gpus = GPUtil.getGPUs()
                    gpu_info = {}
                    for i, gpu in enumerate(gpus):
                        gpu_info[f'gpu_{i}'] = {
                            'name': gpu.name,
                            'memory_used_percent': gpu.memoryUtil * 100,
                            'memory_used_mb': gpu.memoryUsed,
                            'memory_total_mb': gpu.memoryTotal,
                            'temperature': gpu.temperature,
                            'load_percent': gpu.load * 100 if gpu.load else 0
                        }
                    return gpu_info
                except:
                    return {'error': 'No GPU detected or GPUtil not available'}
        
        return HardwareMonitor()
    
    def test_compressed_model(self, model_path: str, test_input_size: tuple = (1, 3, 192, 640)) -> dict:
        """Test a compressed model for loading and inference"""
        print(f"\nTesting compressed model: {model_path}")
        
        try:
            # Load the compressed model
            model = load_monodepth2_model(model_path)
            print("✓ Model loaded successfully")
            
            # Create test input
            test_input = torch.randn(test_input_size)
            if torch.cuda.is_available():
                test_input = test_input.cuda()
                model = model.cuda()
            
            # Test inference
            model.eval()
            with torch.no_grad():
                outputs = model(test_input)
            
            print("✓ Inference successful")
            
            # Check output structure
            if isinstance(outputs, dict):
                print(f"✓ Output is dictionary with {len(outputs)} keys")
                for key, value in outputs.items():
                    print(f"  - {key}: {value.shape}")
            else:
                print(f"✓ Output shape: {outputs.shape}")
            
            # Calculate model size
            total_params = sum(p.numel() for p in model.parameters())
            model_size_mb = total_params * 4 / (1024 * 1024)  # Assuming float32
            
            # Measure inference time
            num_runs = 50
            warmup_runs = 10
            
            # Warmup
            with torch.no_grad():
                for _ in range(warmup_runs):
                    _ = model(test_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Measure
            start_time = time.time()
            with torch.no_grad():
                for _ in range(num_runs):
                    _ = model(test_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            avg_inference_time = (end_time - start_time) / num_runs * 1000  # ms
            fps = 1000 / avg_inference_time
            
            # Get hardware metrics
            system_info = self.hardware_monitor.get_system_info()
            gpu_info = self.hardware_monitor.get_gpu_info()
            
            # Load compression stats if available
            compression_stats = None
            stats_path = os.path.join(model_path, 'compression_stats.json')
            if os.path.exists(stats_path):
                with open(stats_path, 'r') as f:
                    compression_stats = json.load(f)
                print("✓ Compression statistics loaded")
            
            return {
                'success': True,
                'total_params': total_params,
                'model_size_mb': model_size_mb,
                'avg_inference_time_ms': avg_inference_time,
                'fps': fps,
                'system_info': system_info,
                'gpu_info': gpu_info,
                'compression_stats': compression_stats
            }
            
        except Exception as e:
            print(f"✗ Error: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def test_all_compressed_models(self, models_dir: str) -> dict:
        """Test all compressed models in the directory"""
        print("=" * 80)
        print("TESTING TRUE COMPRESSED MODELS")
        print("=" * 80)
        
        if not os.path.exists(models_dir):
            print(f"Models directory not found: {models_dir}")
            return {}
        
        # Find all model directories
        model_dirs = []
        for item in os.listdir(models_dir):
            item_path = os.path.join(models_dir, item)
            if os.path.isdir(item_path):
                # Check if it contains compressed_model.pth
                if os.path.exists(os.path.join(item_path, 'compressed_model.pth')):
                    model_dirs.append(item_path)
        
        if not model_dirs:
            print("No compressed model directories found")
            return {}
        
        print(f"Found {len(model_dirs)} compressed model directories")
        
        # Test original model first
        original_model_path = 'models/mono+stereo_640x192'
        if os.path.exists(original_model_path):
            print("\n" + "="*50)
            print("TESTING ORIGINAL MODEL")
            print("="*50)
            original_results = self.test_compressed_model(original_model_path)
        else:
            original_results = {'success': False, 'error': 'Original model not found'}
        
        # Test all compressed models
        results = {
            'original_model': original_results,
            'compressed_models': {}
        }
        
        for model_dir in sorted(model_dirs):
            model_name = os.path.basename(model_dir)
            print(f"\n{'='*50}")
            print(f"TESTING COMPRESSED MODEL: {model_name}")
            print(f"{'='*50}")
            
            model_results = self.test_compressed_model(model_dir)
            results['compressed_models'][model_name] = model_results
        
        return results
    
    def generate_test_report(self, results: dict, output_path: str):
        """Generate a test report"""
        report = []
        report.append("# Compressed Models Test Report")
        report.append("=" * 50)
        report.append("")
        
        # Original model results
        report.append("## Original Model")
        report.append("-" * 30)
        orig = results['original_model']
        if orig['success']:
            report.append(f"Status: ✓ PASSED")
            report.append(f"Parameters: {orig['total_params']:,}")
            report.append(f"Model Size: {orig['model_size_mb']:.2f} MB")
            report.append(f"Inference Time: {orig['avg_inference_time_ms']:.2f} ms")
            report.append(f"FPS: {orig['fps']:.2f}")
        else:
            report.append(f"Status: ✗ FAILED")
            report.append(f"Error: {orig['error']}")
        
        # Compressed models results
        report.append("\n## Compressed Models")
        report.append("-" * 30)
        
        successful_models = 0
        total_models = len(results['compressed_models'])
        
        for model_name, model_result in results['compressed_models'].items():
            report.append(f"\n### {model_name}")
            if model_result['success']:
                report.append(f"Status: ✓ PASSED")
                report.append(f"Parameters: {model_result['total_params']:,}")
                report.append(f"Model Size: {model_result['model_size_mb']:.2f} MB")
                report.append(f"Inference Time: {model_result['avg_inference_time_ms']:.2f} ms")
                report.append(f"FPS: {model_result['fps']:.2f}")
                
                if model_result['compression_stats']:
                    stats = model_result['compression_stats']
                    report.append(f"Compression Type: {stats.get('pruning_type', 'Unknown')}")
                    report.append(f"Sparsity Ratio: {stats.get('sparsity_ratio', 0)*100:.1f}%")
                    report.append(f"Memory Savings: {stats.get('memory_savings_mb', 0):.2f} MB")
                    report.append(f"Compression Ratio: {stats.get('compression_ratio', 0):.3f}")
                
                successful_models += 1
            else:
                report.append(f"Status: ✗ FAILED")
                report.append(f"Error: {model_result['error']}")
        
        # Summary
        report.append(f"\n## Summary")
        report.append("-" * 30)
        report.append(f"Total Models Tested: {total_models}")
        report.append(f"Successful: {successful_models}")
        report.append(f"Failed: {total_models - successful_models}")
        report.append(f"Success Rate: {successful_models/total_models*100:.1f}%")
        
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"\nTest report saved to: {output_path}")
        print(f"Success rate: {successful_models}/{total_models} ({successful_models/total_models*100:.1f}%)")
    
    def compare_with_original(self, results: dict):
        """Compare compressed models with original"""
        if not results['original_model']['success']:
            print("Cannot compare: Original model test failed")
            return
        
        orig = results['original_model']
        print(f"\n{'='*80}")
        print("COMPARISON WITH ORIGINAL MODEL")
        print(f"{'='*80}")
        print(f"Original Model:")
        print(f"  Parameters: {orig['total_params']:,}")
        print(f"  Model Size: {orig['model_size_mb']:.2f} MB")
        print(f"  Inference Time: {orig['avg_inference_time_ms']:.2f} ms")
        print(f"  FPS: {orig['fps']:.2f}")
        
        print(f"\nCompressed Models Comparison:")
        print(f"{'Model':<35} {'Params':<12} {'Size (MB)':<10} {'Time (ms)':<10} {'FPS':<8} {'Speedup':<8} {'Size Red.':<10} {'Mem. Sav.':<10}")
        print("-" * 120)
        
        for model_name, model_result in results['compressed_models'].items():
            if model_result['success']:
                speedup = orig['avg_inference_time_ms'] / model_result['avg_inference_time_ms']
                size_reduction = (1 - model_result['model_size_mb'] / orig['model_size_mb']) * 100
                memory_savings = model_result['compression_stats'].get('memory_savings_mb', 0) if model_result['compression_stats'] else 0
                
                print(f"{model_name:<35} {model_result['total_params']:<12,} {model_result['model_size_mb']:<10.2f} "
                      f"{model_result['avg_inference_time_ms']:<10.2f} {model_result['fps']:<8.2f} "
                      f"{speedup:<8.2f}x {size_reduction:<10.1f}% {memory_savings:<10.2f}MB")

def main():
    parser = argparse.ArgumentParser(description='Test true compressed MonoDepth2 models')
    parser.add_argument('--models_dir', type=str, default='true_compressed_models',
                       help='Directory containing compressed models')
    parser.add_argument('--output_dir', type=str, default='test_results',
                       help='Output directory for test results')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Test all models
    tester = CompressedModelTester()
    results = tester.test_all_compressed_models(args.models_dir)
    
    if results:
        # Generate test report
        report_path = os.path.join(args.output_dir, 'compressed_models_test_report.md')
        tester.generate_test_report(results, report_path)
        
        # Compare with original
        tester.compare_with_original(results)
        
        # Save detailed results
        results_path = os.path.join(args.output_dir, 'compressed_test_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nDetailed test results saved to: {results_path}")
    else:
        print("No models were tested")

if __name__ == '__main__':
    main()
