"""
Performance analysis commands for TinyTorch CLI.

Provides tools for profiling models, analyzing bottlenecks, and comparing architectures.
"""

import sys
from pathlib import Path
from argparse import ArgumentParser, Namespace
from rich.table import Table
from rich.panel import Panel

from .base import BaseCommand
from ..core.exceptions import TinyTorchCLIError

class PerformanceCommand(BaseCommand):
    """Performance analysis and profiling tools."""
    
    @property
    def name(self) -> str:
        return "performance"
    
    @property
    def description(self) -> str:
        return "Performance analysis and ML systems profiling tools"
    
    def safe_import_performance(self):
        """Safely import performance module with helpful error handling."""
        try:
            # Try to import from installed package first
            from tinytorch.core.performance import (
                get_hardware_spec, ModelProfiler, analyze_cifar10_models,
                FLOPsCounter, RooflineModel
            )
            return True, {
                'get_hardware_spec': get_hardware_spec,
                'ModelProfiler': ModelProfiler,
                'analyze_cifar10_models': analyze_cifar10_models,
                'FLOPsCounter': FLOPsCounter,
                'RooflineModel': RooflineModel
            }
        except ImportError:
            try:
                # Try to import from development modules
                sys.path.insert(0, str(Path.cwd() / "modules" / "source" / "17_performance"))
                import performance_dev as perf
                return True, {
                    'get_hardware_spec': perf.get_hardware_spec,
                    'ModelProfiler': perf.ModelProfiler,
                    'analyze_cifar10_models': perf.analyze_cifar10_models,
                    'FLOPsCounter': perf.FLOPsCounter,
                    'RooflineModel': perf.RooflineModel
                }
            except ImportError as e:
                return False, str(e)
    
    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add performance command arguments."""
        subparsers = parser.add_subparsers(
            dest='performance_command',
            help='Performance analysis commands',
            metavar='COMMAND'
        )
        
        # Hardware command
        hw_parser = subparsers.add_parser(
            'hardware',
            help='Display hardware specifications and capabilities'
        )
        
        # CIFAR-10 analysis command
        cifar_parser = subparsers.add_parser(
            'cifar10',
            help='Analyze CIFAR-10 model architectures'
        )
        cifar_parser.add_argument(
            '--output', '-o',
            help='Save analysis results to file'
        )
        cifar_parser.add_argument(
            '--no-plot',
            action='store_true',
            help='Skip generating roofline plot'
        )
        
        # FLOPS analysis command
        flops_parser = subparsers.add_parser(
            'flops',
            help='Count FLOPs for specific operations'
        )
        flops_parser.add_argument(
            'operation',
            choices=['dense', 'conv2d', 'activation'],
            help='Operation type to analyze'
        )
        flops_parser.add_argument(
            '--batch-size', '-b',
            type=int, default=32,
            help='Batch size for analysis'
        )
        flops_parser.add_argument(
            '--input-size', '-i',
            default="784",
            help='Input size (comma-separated for multi-dim)'
        )
        flops_parser.add_argument(
            '--output-size', '-o',
            default="128",
            help='Output size'
        )
        flops_parser.add_argument(
            '--kernel-size', '-k',
            type=int, default=3,
            help='Kernel size for conv2d'
        )
        
        # Compare command
        compare_parser = subparsers.add_parser(
            'compare',
            help='Compare different model architectures'
        )
        compare_parser.add_argument(
            '--models', '-m',
            nargs='+',
            default=['small_cnn', 'deep_cnn'],
            help='Model names to compare'
        )
        compare_parser.add_argument(
            '--input-shape', '-i',
            default="32,3,32,32",
            help='Input tensor shape'
        )
        compare_parser.add_argument(
            '--output', '-o',
            help='Save comparison results'
        )
        
        # Roofline command
        roofline_parser = subparsers.add_parser(
            'roofline',
            help='Generate roofline plot for current hardware'
        )
        roofline_parser.add_argument(
            '--save', '-s',
            default='roofline_analysis.png',
            help='Output file for roofline plot'
        )
    
    def run(self, args: Namespace) -> int:
        """Execute the performance command."""
        if not hasattr(args, 'performance_command') or not args.performance_command:
            self.console.print("❌ No performance subcommand specified", style="red")
            self.console.print("💡 Try: tito performance hardware", style="yellow")
            return 1
        
        # Import performance module
        success, result = self.safe_import_performance()
        if not success:
            self.console.print(f"❌ Performance module not available: {result}", style="red")
            self.console.print("💡 Run: tito export performance", style="yellow")
            return 1
        
        try:
            if args.performance_command == 'hardware':
                return self._run_hardware(result)
            elif args.performance_command == 'cifar10':
                return self._run_cifar10(result, args)
            elif args.performance_command == 'flops':
                return self._run_flops(result, args)
            elif args.performance_command == 'compare':
                return self._run_compare(result, args)
            elif args.performance_command == 'roofline':
                return self._run_roofline(result, args)
            else:
                self.console.print(f"❌ Unknown performance command: {args.performance_command}", style="red")
                return 1
                
        except Exception as e:
            self.console.print(f"❌ Error executing performance command: {e}", style="red")
            return 1
    
    def _run_hardware(self, perf_module) -> int:
        """Run hardware detection and display."""
        try:
            hardware_spec = perf_module['get_hardware_spec']()
            
            # Create hardware info table
            table = Table(title="🖥️ Hardware Specification", show_header=True)
            table.add_column("Component", style="cyan")
            table.add_column("Specification", style="green")
            
            table.add_row("CPU", hardware_spec.cpu_name)
            table.add_row("Cores/Threads", f"{hardware_spec.cpu_cores}/{hardware_spec.cpu_threads}")
            table.add_row("Frequency", f"{hardware_spec.cpu_frequency:.1f} GHz")
            table.add_row("Memory", f"{hardware_spec.memory_size:.1f} GB")
            table.add_row("Est. Memory BW", f"{hardware_spec.memory_bandwidth:.1f} GB/s")
            table.add_row("Est. Peak FLOPS", f"{hardware_spec.peak_flops:.1f} GFLOPS")
            table.add_row("L1 Cache", f"{hardware_spec.l1_cache:.0f} KB")
            table.add_row("L2 Cache", f"{hardware_spec.l2_cache:.0f} KB")
            table.add_row("L3 Cache", f"{hardware_spec.l3_cache:.0f} KB")
            
            self.console.print(table)
            
            # Performance insights
            ridge_point = hardware_spec.peak_flops / hardware_spec.memory_bandwidth
            self.console.print(f"\n💡 Ridge Point: {ridge_point:.2f} FLOPs/byte", style="yellow")
            self.console.print("   Operations with AI < ridge point are memory-bound", style="dim")
            self.console.print("   Operations with AI > ridge point are compute-bound", style="dim")
            
            return 0
        except Exception as e:
            self.console.print(f"❌ Error detecting hardware: {e}", style="red")
            return 1
    
    def _run_cifar10(self, perf_module, args) -> int:
        """Run CIFAR-10 model analysis."""
        try:
            self.console.print("🎯 Starting CIFAR-10 Performance Analysis...", style="bold blue")
            
            # Run analysis
            with self.console.status("Analyzing model architectures..."):
                analysis_results, profiler = perf_module['analyze_cifar10_models']()
            
            # Display results table
            table = Table(title="📊 CIFAR-10 Model Comparison", show_header=True)
            table.add_column("Model", style="cyan")
            table.add_column("GFLOPs", justify="right", style="green")
            table.add_column("Memory (MB)", justify="right", style="yellow")
            table.add_column("Arith. Intensity", justify="right", style="magenta")
            table.add_column("Est. Time (ms)", justify="right", style="red")
            table.add_column("Throughput (samp/s)", justify="right", style="blue")
            
            for model_name, results in analysis_results.items():
                table.add_row(
                    model_name,
                    f"{results['total_gflops']:.2f}",
                    f"{results['total_memory_mb']:.1f}",
                    f"{results['arithmetic_intensity']:.3f}",
                    f"{results['estimated_time_ms']:.2f}",
                    f"{results['estimated_throughput']:.0f}"
                )
            
            self.console.print(table)
            
            # Bottleneck analysis
            bottlenecks = profiler.roofline.analyze_bottlenecks()
            
            if bottlenecks['memory_bound']:
                self.console.print(f"\n🔴 Memory-bound operations: {', '.join(bottlenecks['memory_bound'])}", style="red")
                self.console.print("   💡 Consider: data reuse, kernel fusion, larger batch sizes", style="dim")
                
            if bottlenecks['compute_bound']:
                self.console.print(f"\n🟢 Compute-bound operations: {', '.join(bottlenecks['compute_bound'])}", style="green")
                self.console.print("   💡 Consider: vectorization, algorithmic improvements", style="dim")
                
            if bottlenecks['balanced']:
                self.console.print(f"\n🟡 Balanced operations: {', '.join(bottlenecks['balanced'])}", style="yellow")
                self.console.print("   💡 These operations are well-matched to your hardware", style="dim")
            
            # Optimization suggestions
            suggestions = profiler.roofline.get_optimization_suggestions()
            if suggestions:
                self.console.print("\n💡 Optimization Suggestions:", style="bold yellow")
                for suggestion in suggestions:
                    self.console.print(f"   {suggestion}", style="dim")
            
            # Save results if requested
            if hasattr(args, 'output') and args.output:
                import pickle
                with open(args.output, 'wb') as f:
                    pickle.dump({'analysis_results': analysis_results, 'profiler': profiler}, f)
                self.console.print(f"\n💾 Results saved to {args.output}", style="green")
                
            return 0
        except Exception as e:
            self.console.print(f"❌ Error during CIFAR-10 analysis: {e}", style="red")
            import traceback
            self.console.print(traceback.format_exc(), style="dim red")
            return 1
    
    def _run_flops(self, perf_module, args) -> int:
        """Run FLOPS counting for specific operations."""
        try:
            counter = perf_module['FLOPsCounter']()
            
            if args.operation == 'dense':
                input_features = int(args.input_size)
                output_features = int(args.output_size)
                
                flop_info = counter.count_dense_layer(input_features, output_features, args.batch_size)
                
                self.console.print(f"🔢 Dense Layer Analysis", style="bold blue")
                self.console.print(f"   Input: {args.batch_size} × {input_features}")
                self.console.print(f"   Output: {args.batch_size} × {output_features}")
                
            elif args.operation == 'conv2d':
                # Parse input size for conv2d (channels, height, width)
                input_dims = [int(x) for x in args.input_size.split(',')]
                if len(input_dims) == 1:
                    input_shape = (args.batch_size, 3, 32, 32)  # Default CIFAR-10
                elif len(input_dims) == 3:
                    input_shape = (args.batch_size, *input_dims)
                else:
                    self.console.print("❌ Conv2D input should be channels,height,width", style="red")
                    return 1
                    
                output_channels = int(args.output_size)
                
                flop_info = counter.count_conv2d_layer(input_shape, output_channels, args.kernel_size)
                
                self.console.print(f"🔲 Conv2D Layer Analysis", style="bold blue")
                self.console.print(f"   Input: {input_shape}")
                self.console.print(f"   Output Channels: {output_channels}")
                self.console.print(f"   Kernel Size: {args.kernel_size}")
                self.console.print(f"   Output Shape: {flop_info['output_shape']}")
                
            elif args.operation == 'activation':
                input_dims = [int(x) for x in args.input_size.split(',')]
                if len(input_dims) == 1:
                    input_shape = (args.batch_size, input_dims[0])
                else:
                    input_shape = (args.batch_size, *input_dims)
                    
                flop_info = counter.count_activation(input_shape, 'relu')
                
                self.console.print(f"⚡ Activation Analysis", style="bold blue")
                self.console.print(f"   Input Shape: {input_shape}")
            
            # Display results
            self.console.print(f"\n📊 Results:")
            self.console.print(f"   FLOPs: {flop_info['flops']:,}")
            self.console.print(f"   GFLOPs: {flop_info['flops']/1e9:.3f}")
            self.console.print(f"   Memory: {flop_info['memory_bytes']:,} bytes")
            self.console.print(f"   Memory: {flop_info['memory_bytes']/(1024**2):.2f} MB")
            
            arithmetic_intensity = flop_info['flops'] / flop_info['memory_bytes'] if flop_info['memory_bytes'] > 0 else 0
            self.console.print(f"   Arithmetic Intensity: {arithmetic_intensity:.3f} FLOPs/byte")
            
            # Performance estimation
            hardware_spec = perf_module['get_hardware_spec']()
            ridge_point = hardware_spec.peak_flops / hardware_spec.memory_bandwidth
            
            if arithmetic_intensity < ridge_point:
                self.console.print(f"   🔴 Memory-bound (AI < {ridge_point:.2f})", style="red")
                self.console.print(f"   💡 Limited by memory bandwidth ({hardware_spec.memory_bandwidth:.1f} GB/s)", style="dim")
            else:
                self.console.print(f"   🟢 Compute-bound (AI > {ridge_point:.2f})", style="green")
                self.console.print(f"   💡 Limited by peak compute ({hardware_spec.peak_flops:.1f} GFLOPS)", style="dim")
                
            return 0
        except Exception as e:
            self.console.print(f"❌ Error calculating FLOPs: {e}", style="red")
            return 1
    
    def _run_compare(self, perf_module, args) -> int:
        """Run model comparison."""
        try:
            # Parse input shape
            input_dims = [int(x) for x in args.input_shape.split(',')]
            
            self.console.print(f"🏁 Model Performance Comparison", style="bold blue")
            self.console.print(f"   Input shape: {input_dims}")
            self.console.print(f"   Models: {', '.join(args.models)}")
            
            # Predefined model configurations (in real usage, would load actual models)
            model_configs = {
                'small_cnn': {'gflops': 0.15, 'memory_mb': 2.1, 'ai': 0.072, 'time_ms': 8.5},
                'deep_cnn': {'gflops': 2.84, 'memory_mb': 15.8, 'ai': 0.180, 'time_ms': 32.1},
                'wide_cnn': {'gflops': 1.92, 'memory_mb': 8.4, 'ai': 0.229, 'time_ms': 21.7},
                'mobile_net': {'gflops': 0.32, 'memory_mb': 4.2, 'ai': 0.076, 'time_ms': 12.3},
                'resnet_lite': {'gflops': 1.15, 'memory_mb': 6.8, 'ai': 0.169, 'time_ms': 18.9}
            }
            
            table = Table(show_header=True)
            table.add_column("Model", style="cyan")
            table.add_column("GFLOPs", justify="right", style="green")
            table.add_column("Memory (MB)", justify="right", style="yellow")
            table.add_column("Arith. Intensity", justify="right", style="magenta")
            table.add_column("Est. Time (ms)", justify="right", style="red")
            table.add_column("Throughput", justify="right", style="blue")
            
            for model_name in args.models:
                if model_name in model_configs:
                    config = model_configs[model_name]
                    throughput = input_dims[0] / (config['time_ms'] / 1000)  # samples/sec
                    
                    table.add_row(
                        model_name,
                        f"{config['gflops']:.2f}",
                        f"{config['memory_mb']:.1f}",
                        f"{config['ai']:.3f}",
                        f"{config['time_ms']:.1f}",
                        f"{throughput:.0f} samp/s"
                    )
                else:
                    table.add_row(
                        model_name,
                        "[red]Unknown[/red]",
                        "[red]Unknown[/red]", 
                        "[red]Unknown[/red]",
                        "[red]Unknown[/red]",
                        "[red]Unknown[/red]"
                    )
            
            self.console.print(table)
            
            # Recommendations
            self.console.print("\n💡 Recommendations:", style="bold yellow")
            self.console.print("   🚀 Fastest: Choose model with lowest Est. Time", style="dim")
            self.console.print("   📱 Mobile: Choose model with lowest Memory + GFLOPs", style="dim")  
            self.console.print("   ⚡ Efficient: Choose model with highest Throughput", style="dim")
            self.console.print("   🎯 Balanced: Consider arithmetic intensity vs your hardware", style="dim")
            
            if hasattr(args, 'output') and args.output:
                # Save comparison data
                import json
                comparison_data = {
                    'input_shape': input_dims,
                    'models': {name: model_configs.get(name, {}) for name in args.models},
                    'timestamp': str(__import__('datetime').datetime.now())
                }
                with open(args.output, 'w') as f:
                    json.dump(comparison_data, f, indent=2)
                self.console.print(f"\n💾 Comparison saved to {args.output}", style="green")
                
            return 0
        except Exception as e:
            self.console.print(f"❌ Error during comparison: {e}", style="red")
            return 1
    
    def _run_roofline(self, perf_module, args) -> int:
        """Generate roofline plot."""
        try:
            self.console.print("📈 Generating Roofline Plot...", style="bold blue")
            
            # Get hardware specs
            hardware_spec = perf_module['get_hardware_spec']()
            roofline_model = perf_module['RooflineModel'](hardware_spec)
            
            # Add some sample measurements for demonstration
            roofline_model.add_measurement("Sample_Conv2D", 1.2e9, 5e6, 0.05)
            roofline_model.add_measurement("Sample_Dense", 4e7, 2e5, 0.002)
            roofline_model.add_measurement("Sample_Activation", 1e6, 1e6, 0.001)
            
            # Generate plot
            roofline_model.plot_roofline(save_path=args.save)
            
            self.console.print(f"✅ Roofline plot generated: {args.save}", style="green")
            self.console.print("\n💡 Roofline Analysis Insights:", style="yellow")
            self.console.print("   • Points below the roofline are achievable", style="dim")
            self.console.print("   • Left side: memory-bound operations", style="dim")
            self.console.print("   • Right side: compute-bound operations", style="dim")
            self.console.print("   • Ridge point: optimal arithmetic intensity", style="dim")
            
            return 0
        except Exception as e:
            self.console.print(f"❌ Error generating roofline plot: {e}", style="red")
            return 1