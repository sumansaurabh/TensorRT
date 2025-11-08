#!/usr/bin/env python3
"""
Demonstration of enhanced attention layer information in TensorRT Engine Explorer.

This script shows how to use the new features for analyzing Myelin-fused attention
layers and other optimized attention implementations.
"""

import sys
from pathlib import Path

# Add trex to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from trex.engine_plan import EnginePlan
from trex.layer import Layer


def analyze_attention_layers(engine_plan_path: str):
    """
    Analyze an engine plan and report on attention layers.
    
    Args:
        engine_plan_path: Path to the engine graph JSON file
    """
    print("=" * 80)
    print(f"Analyzing Engine Plan: {engine_plan_path}")
    print("=" * 80)
    
    # Load the engine plan
    plan = EnginePlan(engine_plan_path)
    
    print(f"\nTotal layers: {len(plan.layers)}")
    
    # Find attention layers
    attention_layers = [layer for layer in plan.layers if layer.is_attention_layer]
    
    if attention_layers:
        print(f"\n🔥 Found {len(attention_layers)} attention layer(s):")
        print("-" * 80)
        
        for i, layer in enumerate(attention_layers, 1):
            print(f"\n{i}. {layer.name}")
            print(f"   Type: {layer.type}")
            print(f"   Fusion: {layer.attention_fusion_type}")
            
            # Show quantization info
            quant = layer.quantization_info
            if quant['has_quantization']:
                print(f"   Quantization: {quant['quantization_mode']}")
                if quant['activation_range']:
                    print(f"   Range: {quant['activation_range']}")
            
            # Show parsed metadata
            if layer.parsed_metadata:
                print(f"   Metadata: {layer.parsed_metadata}")
            
            # Show implementation details
            details = layer.implementation_details
            if details['tactic_name']:
                tactic = details['tactic_name']
                if len(tactic) > 60:
                    tactic = tactic[:57] + "..."
                print(f"   Tactic: {tactic}")
    else:
        print("\n⚠ No attention layers detected in this engine plan.")
    
    # Analyze quantization usage
    print("\n" + "=" * 80)
    print("Quantization Analysis")
    print("=" * 80)
    
    quantized_layers = [layer for layer in plan.layers 
                       if layer.quantization_info['has_quantization']]
    
    print(f"\nQuantized layers: {len(quantized_layers)} / {len(plan.layers)}")
    
    # Count by quantization mode
    quant_modes = {}
    for layer in quantized_layers:
        mode = layer.quantization_info['quantization_mode'] or 'Unknown'
        quant_modes[mode] = quant_modes.get(mode, 0) + 1
    
    if quant_modes:
        print("\nQuantization modes:")
        for mode, count in sorted(quant_modes.items()):
            print(f"  {mode}: {count} layers")
    
    # Show layers with tactics
    print("\n" + "=" * 80)
    print("Implementation Tactics")
    print("=" * 80)
    
    layers_with_tactics = [layer for layer in plan.layers 
                          if layer.implementation_details['tactic_name']]
    
    print(f"\nLayers with tactics: {len(layers_with_tactics)} / {len(plan.layers)}")
    
    # Show a few example tactics
    if layers_with_tactics:
        print("\nExample tactics (first 5):")
        for i, layer in enumerate(layers_with_tactics[:5], 1):
            tactic = layer.implementation_details['tactic_name']
            if len(tactic) > 70:
                tactic = tactic[:67] + "..."
            print(f"  {i}. {layer.name[:40]:40s} -> {tactic}")


def demonstrate_layer_properties():
    """
    Demonstrate the new Layer properties with a mock layer.
    """
    print("\n" + "=" * 80)
    print("Demonstrating New Layer Properties")
    print("=" * 80)
    
    # Create a mock attention layer
    mock_attention_layer = {
        'Name': 'myelin_fused_attention_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'fmha_v2_flash_attention_kernel',
        'TacticValue': '0xabcdef123456',
        'Metadata': 'impl:FlashAttention+version:2.0+heads:8',
        'Inputs': [{
            'Name': 'qkv_input',
            'Dimensions': [1, 128, 768],
            'Format/Datatype': 'FP16 NCHW'
        }],
        'Outputs': [{
            'Name': 'attention_output',
            'Dimensions': [1, 128, 768],
            'Format/Datatype': 'FP16 NCHW'
        }],
    }
    
    layer = Layer(mock_attention_layer)
    
    print(f"\nLayer: {layer.name}")
    print(f"Type: {layer.type}")
    print(f"\nNew Properties:")
    print(f"  is_attention_layer: {layer.is_attention_layer}")
    print(f"  attention_fusion_type: {layer.attention_fusion_type}")
    print(f"  parsed_metadata: {layer.parsed_metadata}")
    print(f"  quantization_info: {layer.quantization_info}")
    
    print(f"\nEnhanced Tooltip (first 300 chars):")
    tooltip = layer.tooltip().replace('\\\\n', '\n  ')
    print(f"  {tooltip[:300]}...")


def main():
    """Main demonstration function."""
    print("\n" + "=" * 80)
    print("TensorRT Engine Explorer - Attention Layer Enhancement Demo")
    print("=" * 80)
    
    # Demonstrate with mock layer
    demonstrate_layer_properties()
    
    # Try to analyze a real engine plan if available
    test_file = Path(__file__).parent.parent / 'tests' / 'inputs' / 'mobilenet.qat.onnx.engine.graph.json'
    
    if test_file.exists():
        print("\n")
        analyze_attention_layers(str(test_file))
    else:
        print("\n⚠ Test engine plan not found. Skipping real engine analysis.")
    
    print("\n" + "=" * 80)
    print("Demo Complete!")
    print("=" * 80)
    print("\nKey Features:")
    print("  ✓ Automatic detection of attention layers")
    print("  ✓ Identification of FlashAttention and Myelin fusion")
    print("  ✓ Detailed quantization information")
    print("  ✓ Parsed metadata display")
    print("  ✓ Enhanced tooltips with structured information")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
