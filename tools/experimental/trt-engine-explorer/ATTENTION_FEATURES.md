# Enhanced Attention Layer Information

This document describes the enhancements made to TensorRT Engine Explorer (trex) to provide more detailed information about Myelin-fused attention layers and other attention optimizations.

## Overview

The enhancements add comprehensive support for analyzing attention layers in TensorRT engine plans, including:

- **Automatic detection** of attention layers and fusion strategies
- **FlashAttention identification** from tactic names
- **Quantization information** including implicit quantization modes
- **Metadata parsing** with structured display
- **Enhanced tooltips** with attention-specific details

## New Features

### 1. Attention Layer Detection

The `Layer` class now includes properties to identify and analyze attention layers:

```python
from trex.engine_plan import EnginePlan

plan = EnginePlan('engine.graph.json')

for layer in plan.layers:
    if layer.is_attention_layer:
        print(f"Found attention layer: {layer.name}")
        print(f"Fusion type: {layer.attention_fusion_type}")
```

**Supported Fusion Types:**
- `FlashAttention` - Detected from tactic names containing "flash" or "fmha"
- `FusedAttention` - Detected from tactic names with "fused_attention"
- `cuDNN Attention` - Detected from cuDNN attention kernels
- `Myelin-Fused Attention` - Detected from Myelin layers with attention patterns
- `Attention` - Generic attention operations

### 2. Enhanced Layer Properties

#### `is_attention_layer`
Returns `True` if the layer implements attention operations.

```python
if layer.is_attention_layer:
    print("This is an attention layer")
```

#### `attention_fusion_type`
Returns the type of attention fusion used (e.g., "FlashAttention", "Myelin-Fused Attention").

```python
fusion_type = layer.attention_fusion_type
if fusion_type:
    print(f"Using {fusion_type}")
```

#### `quantization_info`
Returns detailed quantization information:

```python
quant = layer.quantization_info
if quant['has_quantization']:
    print(f"Quantization mode: {quant['quantization_mode']}")
    print(f"Precision: {quant['precision']}")
    if quant['activation_range']:
        print(f"Range: {quant['activation_range']}")
    if quant['is_qdq']:
        print("Uses QDQ (Quantize-Dequantize)")
```

**Quantization Info Fields:**
- `has_quantization`: Boolean indicating if layer uses quantization
- `quantization_mode`: String like "INT8", "FP16", etc.
- `precision`: Data precision (FP32, FP16, etc.)
- `activation_range`: Tuple of (min, max) values for activations
- `is_qdq`: Boolean indicating QDQ origin

#### `parsed_metadata`
Returns the layer's metadata as a parsed dictionary:

```python
metadata = layer.parsed_metadata
for key, value in metadata.items():
    print(f"{key}: {value}")
```

#### `implementation_details`
Returns comprehensive implementation details:

```python
details = layer.implementation_details
print(f"Tactic: {details['tactic_name']}")
print(f"Layer type: {details['layer_type']}")
print(f"Metadata: {details['metadata']}")
```

### 3. Enhanced Tooltips

The `tooltip()` method now provides structured, attention-aware information:

```python
tooltip = layer.tooltip()
# Tooltip includes:
# - Attention fusion indicators (🔥)
# - Tactic names for implementation details
# - Quantization information (⚡)
# - Parsed metadata in readable format
# - Standard layer details
```

**Tooltip Structure:**
1. **Attention Information** (if applicable)
   - Fusion type with 🔥 indicator
   - Tactic name
   
2. **Quantization Information** (if applicable)
   - Mode and precision with ⚡ indicator
   - Activation ranges
   
3. **Parsed Metadata** (if available)
   - Key-value pairs from Metadata field
   
4. **Layer Details**
   - Standard layer properties
   - Filtered for readability

### 4. Utility Functions

The new `trex.attention_utils` module provides utility functions:

#### `parse_metadata(metadata_str)`
Parses the Metadata field which uses special delimiters.

```python
from trex.attention_utils import parse_metadata

metadata_dict = parse_metadata(layer.raw_dict.get('Metadata'))
```

#### `detect_attention_fusion(tactic_name, layer_type, layer_name)`
Detects attention fusion patterns.

```python
from trex.attention_utils import detect_attention_fusion

is_attention, fusion_type = detect_attention_fusion(
    tactic_name="flash_attention_kernel",
    layer_type="Myelin",
    layer_name="attention_layer"
)
```

#### `parse_quantization_info(layer_dict)`
Extracts quantization information from a layer dictionary.

```python
from trex.attention_utils import parse_quantization_info

quant_info = parse_quantization_info(layer.raw_dict)
```

#### `get_layer_implementation_details(layer_dict)`
Convenience function that combines all parsing functions.

```python
from trex.attention_utils import get_layer_implementation_details

details = get_layer_implementation_details(layer.raw_dict)
```

## Usage Examples

### Example 1: Find All Attention Layers

```python
from trex.engine_plan import EnginePlan

plan = EnginePlan('model.engine.graph.json')

attention_layers = [layer for layer in plan.layers if layer.is_attention_layer]

print(f"Found {len(attention_layers)} attention layers:")
for layer in attention_layers:
    print(f"  - {layer.name}: {layer.attention_fusion_type}")
```

### Example 2: Analyze Quantization

```python
from trex.engine_plan import EnginePlan

plan = EnginePlan('model.engine.graph.json')

quantized = [l for l in plan.layers if l.quantization_info['has_quantization']]
int8_layers = [l for l in quantized if l.quantization_info['quantization_mode'] == 'INT8']

print(f"Quantized layers: {len(quantized)}/{len(plan.layers)}")
print(f"INT8 layers: {len(int8_layers)}")
```

### Example 3: Export Attention Layer Details

```python
from trex.engine_plan import EnginePlan
import json

plan = EnginePlan('model.engine.graph.json')

attention_details = []
for layer in plan.layers:
    if layer.is_attention_layer:
        attention_details.append({
            'name': layer.name,
            'fusion_type': layer.attention_fusion_type,
            'metadata': layer.parsed_metadata,
            'quantization': layer.quantization_info,
            'tactic': layer.implementation_details['tactic_name']
        })

with open('attention_layers.json', 'w') as f:
    json.dump(attention_details, f, indent=2)
```

### Example 4: Generate Report

```python
from trex.engine_plan import EnginePlan

plan = EnginePlan('model.engine.graph.json')

print("Attention Layer Report")
print("=" * 80)

for layer in plan.layers:
    if layer.is_attention_layer:
        print(f"\nLayer: {layer.name}")
        print(f"  Fusion: {layer.attention_fusion_type}")
        
        quant = layer.quantization_info
        if quant['has_quantization']:
            print(f"  Quantization: {quant['quantization_mode']}")
        
        if layer.parsed_metadata:
            print(f"  Metadata:")
            for k, v in layer.parsed_metadata.items():
                print(f"    {k}: {v}")
```

## Demo Script

A demonstration script is provided at `examples/attention_layer_demo.py`:

```bash
cd tools/experimental/trt-engine-explorer
python3 examples/attention_layer_demo.py
```

This script demonstrates:
- Creating mock attention layers
- Analyzing real engine plans
- Using the new properties and methods
- Generating reports

## Testing

Run the test suite to verify the enhancements:

```bash
cd tools/experimental/trt-engine-explorer
python3 -m pytest tests/test_layer.py tests/test_engine_plan.py -v
```

Or run the comprehensive test script:

```bash
python3 test_attention_enhancements.py
```

## Backward Compatibility

All enhancements are backward compatible:
- Existing code continues to work without modifications
- New properties return sensible defaults for non-attention layers
- The `tooltip()` method maintains the same signature
- All existing tests pass without changes

## Implementation Details

### Files Modified
- `trex/layer.py` - Enhanced Layer class with new properties and improved tooltip

### Files Added
- `trex/attention_utils.py` - Utility functions for parsing and detection
- `examples/attention_layer_demo.py` - Demonstration script
- `ATTENTION_FEATURES.md` - This documentation

### Key Design Decisions

1. **Lazy Evaluation**: Implementation details are cached and computed only when accessed
2. **Graceful Degradation**: Missing fields are handled gracefully with defaults
3. **Extensibility**: Easy to add new fusion types and detection patterns
4. **Performance**: Minimal overhead for non-attention layers

## Future Enhancements

Potential future improvements:
- Support for more attention variants (e.g., sparse attention, local attention)
- Performance metrics specific to attention operations
- Visualization of attention layer graphs
- Comparison tools for different attention implementations
- Integration with profiling data for attention-specific analysis

## Contributing

When adding new attention fusion patterns:

1. Update `detect_attention_fusion()` in `trex/attention_utils.py`
2. Add test cases in the test suite
3. Update this documentation with the new pattern
4. Ensure backward compatibility

## References

- [TensorRT Engine Inspector](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#engine-inspector)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [TensorRT Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
