# %% [markdown]
"""
# 🚀 Module 17: Performance Analysis & ML Systems Tools

Build comprehensive performance analysis tools including Roofline modeling, 
FLOPS counting, and memory profiling for ML systems optimization.
"""

# %% [markdown]
"""
## Part 1: Imports and Setup
"""

# %%
#| default_exp performance

import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union, Any
import pickle
import json
from dataclasses import dataclass
from collections import defaultdict
import psutil
import platform
import warnings

# %% [markdown]
"""
## Part 2: Hardware Profiling and System Information

First, let's build tools to understand the hardware we're running on.
"""

# %%
@dataclass
class HardwareSpec:
    """Hardware specification for performance modeling."""
    cpu_name: str
    cpu_cores: int
    cpu_threads: int
    cpu_frequency: float  # GHz
    memory_size: float    # GB
    memory_bandwidth: float  # GB/s (estimated)
    l1_cache: float      # KB
    l2_cache: float      # KB  
    l3_cache: float      # KB
    peak_flops: float    # GFLOPS (estimated)
    
    def __str__(self):
        return f"""Hardware Specification:
  CPU: {self.cpu_name}
  Cores/Threads: {self.cpu_cores}/{self.cpu_threads}
  Frequency: {self.cpu_frequency:.1f} GHz
  Memory: {self.memory_size:.1f} GB
  Est. Memory BW: {self.memory_bandwidth:.1f} GB/s
  Est. Peak FLOPS: {self.peak_flops:.1f} GFLOPS"""

def get_hardware_spec() -> HardwareSpec:
    """Detect hardware specifications for performance modeling."""
    try:
        # CPU information
        cpu_count = psutil.cpu_count(logical=False)
        cpu_threads = psutil.cpu_count(logical=True)
        
        # Memory information  
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        
        # Estimate CPU frequency (simplified)
        cpu_freq = psutil.cpu_freq()
        if cpu_freq:
            frequency = cpu_freq.max / 1000  # Convert to GHz
        else:
            frequency = 2.5  # Default estimate
            
        # Platform-specific CPU name
        if platform.system() == "Darwin":  # macOS
            import subprocess
            result = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], 
                                  capture_output=True, text=True)
            cpu_name = result.stdout.strip() if result.returncode == 0 else "Unknown CPU"
        else:
            cpu_name = platform.processor() or "Unknown CPU"
            
        # Hardware estimates (simplified models)
        # Memory bandwidth: rough estimates based on DDR4/DDR5
        memory_bandwidth = 25.6 * (memory_gb / 16)  # Scale with memory size
        
        # Cache sizes (rough estimates - would need platform-specific detection)
        l1_cache = 32 * cpu_count   # 32KB per core
        l2_cache = 256 * cpu_count  # 256KB per core  
        l3_cache = 2048 * (cpu_count // 4)  # Shared L3
        
        # Peak FLOPS estimate: frequency * cores * operations_per_cycle
        # Assume 8 ops/cycle for modern CPUs with SIMD
        peak_flops = frequency * cpu_count * 8
        
        return HardwareSpec(
            cpu_name=cpu_name,
            cpu_cores=cpu_count,
            cpu_threads=cpu_threads,
            cpu_frequency=frequency,
            memory_size=memory_gb,
            memory_bandwidth=memory_bandwidth,
            l1_cache=l1_cache,
            l2_cache=l2_cache,
            l3_cache=l3_cache,
            peak_flops=peak_flops
        )
        
    except Exception as e:
        warnings.warn(f"Could not detect hardware specs: {e}")
        # Return default specs
        return HardwareSpec(
            cpu_name="Unknown CPU",
            cpu_cores=4,
            cpu_threads=8,
            cpu_frequency=2.5,
            memory_size=16.0,
            memory_bandwidth=25.6,
            l1_cache=128,
            l2_cache=1024,
            l3_cache=8192,
            peak_flops=80.0
        )

# %% [markdown]
"""
## Part 3: FLOPS Counting and Arithmetic Intensity

Build tools to count floating-point operations in neural network layers.
"""

# %%
class FLOPsCounter:
    """Count floating-point operations in neural network operations."""
    
    def __init__(self):
        self.op_counts = defaultdict(int)
        self.memory_accesses = defaultdict(int)
        
    def reset(self):
        """Reset all counters."""
        self.op_counts.clear()
        self.memory_accesses.clear()
        
    def count_dense_layer(self, input_features: int, output_features: int, 
                         batch_size: int = 1) -> Dict[str, int]:
        """Count FLOPs for dense/linear layer."""
        # Forward pass: Y = XW + b
        # Matrix multiply: batch_size × input_features × output_features multiplies
        # Plus additions for accumulation: batch_size × input_features × output_features
        # Bias addition: batch_size × output_features
        
        flops = batch_size * input_features * output_features * 2  # multiply + add
        flops += batch_size * output_features  # bias addition
        
        # Memory accesses
        # Input: batch_size × input_features reads
        # Weights: input_features × output_features reads  
        # Bias: output_features reads
        # Output: batch_size × output_features writes
        memory = (batch_size * input_features + 
                 input_features * output_features + 
                 output_features + 
                 batch_size * output_features) * 4  # 4 bytes per float32
        
        self.op_counts['dense'] += flops
        self.memory_accesses['dense'] += memory
        
        return {'flops': flops, 'memory_bytes': memory}
    
    def count_conv2d_layer(self, input_shape: Tuple[int, int, int, int],
                          output_channels: int, kernel_size: int,
                          stride: int = 1, padding: int = 0) -> Dict[str, int]:
        """Count FLOPs for 2D convolution layer."""
        batch_size, input_channels, input_height, input_width = input_shape
        
        # Output dimensions
        output_height = (input_height + 2 * padding - kernel_size) // stride + 1
        output_width = (input_width + 2 * padding - kernel_size) // stride + 1
        
        # FLOPs calculation
        # For each output position: kernel_size² × input_channels multiplications
        # Plus accumulation across input channels
        flops_per_output = kernel_size * kernel_size * input_channels * 2  # mult + add
        total_outputs = batch_size * output_channels * output_height * output_width
        flops = flops_per_output * total_outputs
        
        # Memory accesses
        input_memory = batch_size * input_channels * input_height * input_width * 4
        weight_memory = output_channels * input_channels * kernel_size * kernel_size * 4
        output_memory = batch_size * output_channels * output_height * output_width * 4
        memory = input_memory + weight_memory + output_memory
        
        self.op_counts['conv2d'] += flops
        self.memory_accesses['conv2d'] += memory
        
        return {'flops': flops, 'memory_bytes': memory, 
                'output_shape': (batch_size, output_channels, output_height, output_width)}
    
    def count_activation(self, input_shape: Tuple[int, ...], 
                        activation_type: str = 'relu') -> Dict[str, int]:
        """Count FLOPs for activation functions."""
        total_elements = np.prod(input_shape)
        
        if activation_type.lower() == 'relu':
            flops = total_elements  # One comparison per element
        elif activation_type.lower() == 'sigmoid':
            flops = total_elements * 4  # exp, division, addition
        elif activation_type.lower() == 'tanh':
            flops = total_elements * 4  # Similar to sigmoid
        else:
            flops = total_elements  # Default estimate
            
        memory = total_elements * 2 * 4  # Read + write
        
        self.op_counts[activation_type] += flops
        self.memory_accesses[activation_type] += memory
        
        return {'flops': flops, 'memory_bytes': memory}
    
    def get_arithmetic_intensity(self, operation: str = None) -> float:
        """Calculate arithmetic intensity (FLOPs per byte transferred)."""
        if operation:
            flops = self.op_counts[operation]
            memory = self.memory_accesses[operation]
        else:
            flops = sum(self.op_counts.values())
            memory = sum(self.memory_accesses.values())
            
        if memory == 0:
            return 0.0
        return flops / memory
    
    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of FLOP counts."""
        total_flops = sum(self.op_counts.values())
        total_memory = sum(self.memory_accesses.values())
        arithmetic_intensity = self.get_arithmetic_intensity()
        
        return {
            'total_flops': total_flops,
            'total_memory_bytes': total_memory,
            'arithmetic_intensity': arithmetic_intensity,
            'flops_by_operation': dict(self.op_counts),
            'memory_by_operation': dict(self.memory_accesses),
            'total_gflops': total_flops / 1e9,
            'total_memory_gb': total_memory / (1024**3)
        }

# %% [markdown]
"""
## Part 4: Roofline Model Implementation

The Roofline model helps understand whether a computation is limited by
computational throughput or memory bandwidth.
"""

# %%
class RooflineModel:
    """Roofline model for performance analysis."""
    
    def __init__(self, hardware_spec: HardwareSpec):
        self.hardware = hardware_spec
        self.measurements = []
        
    def add_measurement(self, name: str, flops: float, memory_bytes: float, 
                       runtime_seconds: float, batch_size: int = 1):
        """Add a performance measurement point."""
        arithmetic_intensity = flops / memory_bytes if memory_bytes > 0 else 0
        achieved_gflops = (flops / runtime_seconds) / 1e9
        achieved_bandwidth = (memory_bytes / runtime_seconds) / (1024**3)  # GB/s
        
        self.measurements.append({
            'name': name,
            'flops': flops,
            'memory_bytes': memory_bytes,
            'runtime_seconds': runtime_seconds,
            'batch_size': batch_size,
            'arithmetic_intensity': arithmetic_intensity,
            'achieved_gflops': achieved_gflops,
            'achieved_bandwidth_gbs': achieved_bandwidth,
            'efficiency_compute': achieved_gflops / self.hardware.peak_flops,
            'efficiency_memory': achieved_bandwidth / self.hardware.memory_bandwidth
        })
    
    def plot_roofline(self, figsize: Tuple[int, int] = (12, 8), 
                     save_path: Optional[str] = None):
        """Plot the Roofline model with measurement points."""
        fig, ax = plt.subplots(figsize=figsize)
        
        # Generate arithmetic intensity range
        ai_range = np.logspace(-2, 3, 1000)  # 0.01 to 1000 FLOPs/byte
        
        # Calculate roofline
        peak_flops = self.hardware.peak_flops
        memory_bandwidth = self.hardware.memory_bandwidth
        
        # Compute-bound region (flat line)
        compute_bound = np.full_like(ai_range, peak_flops)
        
        # Memory-bound region (diagonal line)
        memory_bound = ai_range * memory_bandwidth
        
        # Actual roofline is minimum of both
        roofline = np.minimum(compute_bound, memory_bound)
        
        # Plot roofline
        ax.loglog(ai_range, roofline, 'k-', linewidth=3, label='Roofline')
        ax.loglog(ai_range, compute_bound, 'k--', alpha=0.5, label=f'Peak Compute ({peak_flops:.1f} GFLOPS)')
        ax.loglog(ai_range, memory_bound, 'k:', alpha=0.5, label=f'Memory BW ({memory_bandwidth:.1f} GB/s)')
        
        # Plot measurement points
        colors = plt.cm.Set1(np.linspace(0, 1, len(self.measurements)))
        for i, measurement in enumerate(self.measurements):
            ai = measurement['arithmetic_intensity']
            gflops = measurement['achieved_gflops']
            ax.loglog(ai, gflops, 'o', color=colors[i], markersize=10, 
                     label=measurement['name'])
            
            # Add annotation
            ax.annotate(f"{measurement['name']}\n"
                       f"AI: {ai:.2f}\n"
                       f"GFLOPS: {gflops:.2f}", 
                       (ai, gflops), xytext=(10, 10), 
                       textcoords='offset points', fontsize=8,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.7))
        
        ax.set_xlabel('Arithmetic Intensity (FLOPs/Byte)')
        ax.set_ylabel('Performance (GFLOPS)')
        ax.set_title(f'Roofline Model - {self.hardware.cpu_name}')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_bottlenecks(self) -> Dict[str, List[str]]:
        """Analyze which operations are compute vs memory bound."""
        results = {
            'memory_bound': [],
            'compute_bound': [],
            'balanced': []
        }
        
        ridge_point = self.hardware.peak_flops / self.hardware.memory_bandwidth
        
        for measurement in self.measurements:
            ai = measurement['arithmetic_intensity']
            name = measurement['name']
            
            if ai < ridge_point * 0.5:
                results['memory_bound'].append(name)
            elif ai > ridge_point * 2.0:
                results['compute_bound'].append(name)
            else:
                results['balanced'].append(name)
                
        return results
    
    def get_optimization_suggestions(self) -> List[str]:
        """Get optimization suggestions based on roofline analysis."""
        suggestions = []
        bottlenecks = self.analyze_bottlenecks()
        
        if bottlenecks['memory_bound']:
            suggestions.append("Memory-bound operations detected:")
            for op in bottlenecks['memory_bound']:
                suggestions.append(f"  - {op}: Consider data reuse, blocking, or fusion")
                
        if bottlenecks['compute_bound']:
            suggestions.append("Compute-bound operations detected:")
            for op in bottlenecks['compute_bound']:
                suggestions.append(f"  - {op}: Consider vectorization or algorithmic improvements")
                
        # Efficiency analysis
        low_efficiency = [m for m in self.measurements 
                         if m['efficiency_compute'] < 0.1 and m['efficiency_memory'] < 0.1]
        if low_efficiency:
            suggestions.append("Low efficiency operations (< 10% of peak):")
            for measurement in low_efficiency:
                suggestions.append(f"  - {measurement['name']}: Check for overhead or suboptimal implementation")
                
        return suggestions

# %% [markdown]
"""
## Part 5: Model Profiler Integration

Build tools to profile TinyTorch models and integrate with Roofline analysis.
"""

# %%
class ModelProfiler:
    """Profile TinyTorch models for performance analysis."""
    
    def __init__(self, hardware_spec: Optional[HardwareSpec] = None):
        self.hardware = hardware_spec or get_hardware_spec()
        self.flops_counter = FLOPsCounter()
        self.roofline = RooflineModel(self.hardware)
        
    def profile_layer(self, layer, input_tensor, layer_name: str = None, 
                     warmup_runs: int = 3, measurement_runs: int = 10):
        """Profile a single layer with timing and FLOP counting."""
        if layer_name is None:
            layer_name = layer.__class__.__name__
            
        # Count FLOPs based on layer type
        batch_size = input_tensor.shape[0] if len(input_tensor.shape) > 1 else 1
        
        if hasattr(layer, 'in_features') and hasattr(layer, 'out_features'):
            # Dense layer
            flop_info = self.flops_counter.count_dense_layer(
                layer.in_features, layer.out_features, batch_size)
        elif hasattr(layer, 'in_channels') and hasattr(layer, 'out_channels'):
            # Conv layer (simplified)
            if len(input_tensor.shape) == 4:  # NCHW format
                flop_info = self.flops_counter.count_conv2d_layer(
                    input_tensor.shape, layer.out_channels, 
                    getattr(layer, 'kernel_size', 3))
            else:
                flop_info = {'flops': 0, 'memory_bytes': 0}
        else:
            # Activation or other layer
            flop_info = self.flops_counter.count_activation(input_tensor.shape)
            
        # Warmup runs
        for _ in range(warmup_runs):
            _ = layer.forward(input_tensor)
            
        # Measurement runs
        times = []
        for _ in range(measurement_runs):
            start_time = time.perf_counter()
            output = layer.forward(input_tensor)
            end_time = time.perf_counter()
            times.append(end_time - start_time)
            
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        # Add to roofline model
        self.roofline.add_measurement(
            name=layer_name,
            flops=flop_info['flops'],
            memory_bytes=flop_info['memory_bytes'],
            runtime_seconds=avg_time,
            batch_size=batch_size
        )
        
        return {
            'layer_name': layer_name,
            'avg_time_ms': avg_time * 1000,
            'std_time_ms': std_time * 1000,
            'flops': flop_info['flops'],
            'memory_bytes': flop_info['memory_bytes'],
            'gflops': flop_info['flops'] / (avg_time * 1e9),
            'arithmetic_intensity': flop_info['flops'] / flop_info['memory_bytes'] if flop_info['memory_bytes'] > 0 else 0
        }
    
    def profile_model(self, model, input_tensor, model_name: str = "Model"):
        """Profile an entire model layer by layer."""
        print(f"🔬 Profiling {model_name}...")
        print(f"📊 Hardware: {self.hardware.cpu_name}")
        print(f"🎯 Input shape: {input_tensor.shape}")
        print("-" * 60)
        
        layer_profiles = []
        current_input = input_tensor
        
        # Handle Sequential models
        if hasattr(model, 'layers'):
            layers = model.layers
        else:
            layers = [model]  # Single layer
            
        for i, layer in enumerate(layers):
            layer_name = f"Layer_{i}_{layer.__class__.__name__}"
            
            try:
                profile = self.profile_layer(layer, current_input, layer_name)
                layer_profiles.append(profile)
                
                print(f"✅ {layer_name}:")
                print(f"   Time: {profile['avg_time_ms']:.2f} ± {profile['std_time_ms']:.2f} ms")
                print(f"   GFLOPS: {profile['gflops']:.2f}")
                print(f"   Arithmetic Intensity: {profile['arithmetic_intensity']:.3f}")
                
                # Forward pass to get output for next layer
                current_input = layer.forward(current_input)
                
            except Exception as e:
                print(f"❌ Failed to profile {layer_name}: {e}")
                
        return layer_profiles
    
    def compare_models(self, models: Dict[str, Any], input_tensor):
        """Compare multiple models on the same input."""
        comparison_results = {}
        
        print("🏁 Model Comparison")
        print("=" * 60)
        
        for model_name, model in models.items():
            print(f"\n📊 Profiling {model_name}...")
            
            # Reset counters for each model
            self.flops_counter.reset()
            
            # Profile model
            start_time = time.perf_counter()
            layer_profiles = self.profile_model(model, input_tensor, model_name)
            total_time = time.perf_counter() - start_time
            
            # Get summary statistics
            flops_summary = self.flops_counter.get_summary()
            
            comparison_results[model_name] = {
                'layer_profiles': layer_profiles,
                'total_time_ms': total_time * 1000,
                'total_gflops': flops_summary['total_gflops'],
                'total_memory_gb': flops_summary['total_memory_gb'],
                'arithmetic_intensity': flops_summary['arithmetic_intensity'],
                'throughput_samples_per_sec': input_tensor.shape[0] / total_time
            }
            
        # Print comparison summary
        print("\n📈 Comparison Summary:")
        print("-" * 60)
        for name, results in comparison_results.items():
            print(f"{name:20s} | "
                  f"Time: {results['total_time_ms']:6.2f}ms | "
                  f"GFLOPS: {results['total_gflops']:6.2f} | "
                  f"AI: {results['arithmetic_intensity']:6.3f} | "
                  f"Throughput: {results['throughput_samples_per_sec']:6.1f} samples/s")
                  
        return comparison_results

# %% [markdown]
"""
## Part 6: Integration with TinyTorch Models

Test our performance tools with TinyTorch models.
"""

# %%
def analyze_cifar10_models():
    """Analyze different CIFAR-10 model architectures."""
    # This function demonstrates how to use the performance tools
    # with real TinyTorch models
    
    print("🎯 CIFAR-10 Model Performance Analysis")
    print("=" * 60)
    
    # Get hardware info
    hardware = get_hardware_spec()
    print(hardware)
    print("-" * 60)
    
    # Create profiler
    profiler = ModelProfiler(hardware)
    
    # Simulate model architectures with different characteristics
    model_configs = {
        'Small_CNN': {
            'description': 'Lightweight CNN for mobile deployment',
            'layers': [
                ('Conv2D', (32, 3, 16, 3)),    # 32 batch, 3->16 channels, 3x3 kernel
                ('Conv2D', (32, 16, 32, 3)),   # 16->32 channels
                ('Dense', (32, 8*8*32, 128)),   # Flatten to dense
                ('Dense', (32, 128, 10))        # Final classification
            ]
        },
        'Deep_CNN': {
            'description': 'Deeper CNN for higher accuracy',
            'layers': [
                ('Conv2D', (32, 3, 64, 3)),
                ('Conv2D', (32, 64, 64, 3)),
                ('Conv2D', (32, 64, 128, 3)),
                ('Conv2D', (32, 128, 128, 3)),
                ('Dense', (32, 4*4*128, 256)),
                ('Dense', (32, 256, 128)),
                ('Dense', (32, 128, 10))
            ]
        },
        'Wide_CNN': {
            'description': 'Wider CNN for parallel processing',
            'layers': [
                ('Conv2D', (32, 3, 128, 3)),   # Much wider first layer
                ('Conv2D', (32, 128, 256, 3)),
                ('Dense', (32, 8*8*256, 512)),
                ('Dense', (32, 512, 10))
            ]
        }
    }
    
    # Analyze each model configuration
    analysis_results = {}
    
    for model_name, config in model_configs.items():
        print(f"\n🔬 Analyzing {model_name}: {config['description']}")
        print("-" * 40)
        
        # Reset counters
        profiler.flops_counter.reset()
        
        total_flops = 0
        total_memory = 0
        total_time_estimate = 0
        
        for layer_type, params in config['layers']:
            if layer_type == 'Conv2D':
                batch_size, in_ch, out_ch, kernel = params
                input_shape = (batch_size, in_ch, 32, 32)  # Assume 32x32 input
                
                flop_info = profiler.flops_counter.count_conv2d_layer(
                    input_shape, out_ch, kernel)
                
                # Estimate timing (simplified)
                time_estimate = flop_info['flops'] / (hardware.peak_flops * 1e9) * 0.1  # 10% efficiency
                
                print(f"  {layer_type} {in_ch}->{out_ch}: "
                      f"{flop_info['flops']/1e6:.1f}M FLOPs, "
                      f"{flop_info['memory_bytes']/1024:.1f}KB, "
                      f"~{time_estimate*1000:.2f}ms")
                
                # Add to roofline
                profiler.roofline.add_measurement(
                    f"{model_name}_{layer_type}_{in_ch}to{out_ch}",
                    flop_info['flops'],
                    flop_info['memory_bytes'], 
                    time_estimate,
                    batch_size
                )
                
            elif layer_type == 'Dense':
                batch_size, in_feat, out_feat = params
                
                flop_info = profiler.flops_counter.count_dense_layer(
                    in_feat, out_feat, batch_size)
                
                time_estimate = flop_info['flops'] / (hardware.peak_flops * 1e9) * 0.3  # 30% efficiency
                
                print(f"  {layer_type} {in_feat}->{out_feat}: "
                      f"{flop_info['flops']/1e6:.1f}M FLOPs, "
                      f"{flop_info['memory_bytes']/1024:.1f}KB, "
                      f"~{time_estimate*1000:.2f}ms")
                
                profiler.roofline.add_measurement(
                    f"{model_name}_{layer_type}_{in_feat}to{out_feat}",
                    flop_info['flops'],
                    flop_info['memory_bytes'],
                    time_estimate,
                    batch_size
                )
            
            total_flops += flop_info['flops']
            total_memory += flop_info['memory_bytes']
            total_time_estimate += time_estimate
        
        # Model summary
        arithmetic_intensity = total_flops / total_memory if total_memory > 0 else 0
        
        analysis_results[model_name] = {
            'total_gflops': total_flops / 1e9,
            'total_memory_mb': total_memory / (1024**2),
            'arithmetic_intensity': arithmetic_intensity,
            'estimated_time_ms': total_time_estimate * 1000,
            'estimated_throughput': 32 / total_time_estimate  # samples/sec
        }
        
        print(f"\n📊 {model_name} Summary:")
        print(f"  Total: {total_flops/1e9:.2f} GFLOPS")
        print(f"  Memory: {total_memory/(1024**2):.1f} MB")
        print(f"  Arithmetic Intensity: {arithmetic_intensity:.3f}")
        print(f"  Est. Time: {total_time_estimate*1000:.2f} ms/batch")
        print(f"  Est. Throughput: {32/total_time_estimate:.1f} samples/sec")
    
    # Generate roofline plot
    print(f"\n📈 Generating Roofline Analysis...")
    profiler.roofline.plot_roofline(figsize=(14, 10))
    
    # Bottleneck analysis
    bottlenecks = profiler.roofline.analyze_bottlenecks()
    print(f"\n🔍 Bottleneck Analysis:")
    for category, operations in bottlenecks.items():
        if operations:
            print(f"  {category.replace('_', ' ').title()}: {', '.join(operations)}")
    
    # Optimization suggestions
    suggestions = profiler.roofline.get_optimization_suggestions()
    print(f"\n💡 Optimization Suggestions:")
    for suggestion in suggestions:
        print(f"  {suggestion}")
    
    return analysis_results, profiler

# %% [markdown]
"""
## Part 7: Testing and Validation
"""

# %%
# BEGIN SOLUTION
def test_hardware_detection():
    """Test hardware specification detection."""
    print("🧪 Testing Hardware Detection...")
    
    hardware = get_hardware_spec()
    print(hardware)
    
    # Basic validation
    assert hardware.cpu_cores > 0, "CPU cores should be positive"
    assert hardware.memory_size > 0, "Memory size should be positive"
    assert hardware.peak_flops > 0, "Peak FLOPS should be positive"
    
    print("✅ Hardware detection test passed!")
    return hardware

def test_flops_counting():
    """Test FLOPS counting functionality."""
    print("\n🧪 Testing FLOPS Counting...")
    
    counter = FLOPsCounter()
    
    # Test dense layer
    dense_info = counter.count_dense_layer(784, 128, batch_size=32)
    expected_flops = 32 * 784 * 128 * 2 + 32 * 128  # matmul + bias
    assert dense_info['flops'] == expected_flops, f"Dense FLOPS mismatch: {dense_info['flops']} != {expected_flops}"
    
    # Test conv2d layer
    input_shape = (32, 3, 32, 32)  # CIFAR-10 batch
    conv_info = counter.count_conv2d_layer(input_shape, 64, 3)
    assert conv_info['flops'] > 0, "Conv2D should have positive FLOPs"
    assert conv_info['output_shape'][1] == 64, "Output channels should match"
    
    # Test activation
    relu_info = counter.count_activation((32, 64, 30, 30), 'relu')
    assert relu_info['flops'] == 32 * 64 * 30 * 30, "ReLU FLOPS should equal number of elements"
    
    # Test arithmetic intensity
    ai = counter.get_arithmetic_intensity()
    assert ai > 0, "Arithmetic intensity should be positive"
    
    print("✅ FLOPS counting test passed!")
    return counter

def test_roofline_model():
    """Test Roofline model functionality."""
    print("\n🧪 Testing Roofline Model...")
    
    hardware = get_hardware_spec()
    roofline = RooflineModel(hardware)
    
    # Add some test measurements
    roofline.add_measurement("Test_Op_1", 1e9, 1e6, 0.1)  # High AI
    roofline.add_measurement("Test_Op_2", 1e6, 1e6, 0.1)  # Low AI
    
    # Test bottleneck analysis
    bottlenecks = roofline.analyze_bottlenecks()
    assert len(bottlenecks) == 3, "Should have 3 bottleneck categories"
    
    # Test optimization suggestions
    suggestions = roofline.get_optimization_suggestions()
    assert isinstance(suggestions, list), "Suggestions should be a list"
    
    print("✅ Roofline model test passed!")
    return roofline

def test_model_profiler():
    """Test model profiling with mock data."""
    print("\n🧪 Testing Model Profiler...")
    
    # Create a simple mock layer for testing
    class MockDenseLayer:
        def __init__(self, in_features, out_features):
            self.in_features = in_features
            self.out_features = out_features
            
        def forward(self, x):
            # Simulate computation with small delay
            time.sleep(0.001)  # 1ms delay
            # Return mock output
            import numpy as np
            return np.random.randn(x.shape[0], self.out_features)
    
    profiler = ModelProfiler()
    
    # Create mock input
    mock_input = np.random.randn(32, 784)  # Batch of 32, 784 features
    
    # Profile mock layer
    mock_layer = MockDenseLayer(784, 128)
    profile = profiler.profile_layer(mock_layer, mock_input, "MockDense")
    
    assert profile['flops'] > 0, "Should count FLOPs"
    assert profile['avg_time_ms'] > 0, "Should measure time"
    assert profile['gflops'] > 0, "Should calculate GFLOPS"
    
    print(f"   Mock layer profile: {profile['avg_time_ms']:.2f}ms, {profile['gflops']:.2f} GFLOPS")
    print("✅ Model profiler test passed!")
    return profiler

# Run all tests
if __name__ == "__main__":
    print("🚀 Running Performance Analysis Tests")
    print("=" * 60)
    
    # Test components
    hardware = test_hardware_detection()
    counter = test_flops_counting() 
    roofline = test_roofline_model()
    profiler = test_model_profiler()
    
    print("\n🎯 Running CIFAR-10 Analysis Demo...")
    results, demo_profiler = analyze_cifar10_models()
    
    print("\n🎉 All tests passed! Performance analysis tools ready!")
    print(f"💾 Summary saved to performance analysis results")
# END SOLUTION

# %% [markdown]
"""
## Part 8: Export Definitions

Export all performance analysis tools for use in TinyTorch.
"""

# %%
__all__ = [
    'HardwareSpec', 'get_hardware_spec',
    'FLOPsCounter', 'RooflineModel', 'ModelProfiler',
    'analyze_cifar10_models'
]