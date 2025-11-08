#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Utility functions for parsing and analyzing attention-related layer information
in TensorRT engine plans, including Myelin-fused attention layers.
"""

from typing import Dict, List, Tuple, Optional
import re


def parse_metadata(metadata_str: Optional[str]) -> Dict[str, str]:
    """
    Parse the Metadata field from TensorRT layer information.
    
    The Metadata field uses special delimiters (+ or \x1E or \x1F) to separate
    key-value pairs. This function parses the metadata string and returns a
    dictionary of key-value pairs.
    
    Args:
        metadata_str: The metadata string from the layer's raw_dict
        
    Returns:
        Dictionary of parsed metadata key-value pairs
    """
    if not metadata_str:
        return {}
    
    # Replace special delimiters with a common separator
    # TensorRT uses \x1E (unit separator) and \x1F (record separator)
    # and sometimes '+' as delimiters
    normalized = metadata_str.replace('\x1E', '|').replace('\x1F', '|').replace('++', '|')
    
    metadata_dict = {}
    
    # Split by the delimiter
    parts = [p.strip() for p in normalized.split('|') if p.strip()]
    
    for part in parts:
        # Try to split by common separators like ':', '=', or ' '
        if ':' in part:
            key, value = part.split(':', 1)
            metadata_dict[key.strip()] = value.strip()
        elif '=' in part:
            key, value = part.split('=', 1)
            metadata_dict[key.strip()] = value.strip()
        else:
            # If no separator, treat the whole part as a key with empty value
            metadata_dict[part] = ""
    
    return metadata_dict


def detect_attention_fusion(tactic_name: Optional[str], layer_type: str, 
                           layer_name: str = "") -> Tuple[bool, Optional[str]]:
    """
    Detect if a layer uses attention fusion optimizations like FlashAttention.
    
    Args:
        tactic_name: The TacticName field from the layer
        layer_type: The layer type (e.g., 'CaskConvolution', 'Myelin')
        layer_name: The layer name for additional context
        
    Returns:
        Tuple of (is_attention_layer, fusion_type)
        where fusion_type can be 'FlashAttention', 'FusedAttention', 'Myelin', etc.
    """
    if not tactic_name and not layer_name:
        return False, None
    
    # Check for FlashAttention patterns in tactic name
    if tactic_name:
        tactic_lower = tactic_name.lower()
        
        # FlashAttention patterns
        if 'flash' in tactic_lower or 'fmha' in tactic_lower:
            return True, 'FlashAttention'
        
        # Fused Multi-Head Attention patterns
        if 'fused_attention' in tactic_lower or 'fusedattention' in tactic_lower:
            return True, 'FusedAttention'
        
        # CUDNN attention patterns
        if 'cudnn' in tactic_lower and 'attention' in tactic_lower:
            return True, 'cuDNN Attention'
        
        # Attention-specific GEMM patterns
        if 'attention' in tactic_lower:
            return True, 'Attention'
    
    # Check layer type for Myelin
    if layer_type == 'Myelin' or 'myelin' in layer_type.lower():
        # Check if layer name suggests attention
        if layer_name:
            name_lower = layer_name.lower()
            if any(keyword in name_lower for keyword in 
                   ['attention', 'attn', 'mha', 'self_attention', 'cross_attention']):
                return True, 'Myelin-Fused Attention'
        return False, 'Myelin'
    
    # Check layer name for attention patterns
    if layer_name:
        name_lower = layer_name.lower()
        attention_keywords = ['attention', 'attn', 'mha', 'qkv', 'softmax+matmul']
        if any(keyword in name_lower for keyword in attention_keywords):
            return True, 'Attention'
    
    return False, None


def parse_quantization_info(layer_dict: Dict) -> Dict[str, any]:
    """
    Extract quantization information from a layer's raw dictionary.
    
    Args:
        layer_dict: The raw dictionary containing layer information
        
    Returns:
        Dictionary containing quantization details:
        - has_quantization: bool
        - quantization_mode: str (e.g., 'INT8', 'FP16', 'Implicit')
        - precision: str
        - activation_range: tuple or None
    """
    quant_info = {
        'has_quantization': False,
        'quantization_mode': None,
        'precision': None,
        'activation_range': None,
        'is_qdq': False,
    }
    
    # Check for QDQ (Quantize-Dequantize) origin
    if 'Origin' in layer_dict and layer_dict['Origin'] == 'QDQ':
        quant_info['has_quantization'] = True
        quant_info['is_qdq'] = True
    
    # Check for quantization in layer name
    layer_name = layer_dict.get('Name', '')
    if 'quantize' in layer_name.lower() or 'qdq' in layer_name.lower():
        quant_info['has_quantization'] = True
    
    # Extract precision from inputs/outputs
    if 'Inputs' in layer_dict and layer_dict['Inputs']:
        format_str = layer_dict['Inputs'][0].get('Format/Datatype', '')
        if 'Int8' in format_str or 'INT8' in format_str:
            quant_info['quantization_mode'] = 'INT8'
            quant_info['has_quantization'] = True
        elif 'FP16' in format_str or 'Half' in format_str:
            quant_info['precision'] = 'FP16'
        elif 'FP32' in format_str or 'Float' in format_str:
            quant_info['precision'] = 'FP32'
    
    # Check for activation range in ParameterSubType
    if 'ParameterSubType' in layer_dict:
        subtype = layer_dict['ParameterSubType']
        # Pattern like "[0.000000,127.000000]"
        range_match = re.search(r'\[([0-9.-]+),([0-9.-]+)\]', str(subtype))
        if range_match:
            try:
                min_val = float(range_match.group(1))
                max_val = float(range_match.group(2))
                quant_info['activation_range'] = (min_val, max_val)
            except ValueError:
                pass
    
    # Check weights type for quantization
    if 'Weights' in layer_dict:
        weights = layer_dict['Weights']
        if isinstance(weights, dict) and 'Type' in weights:
            weight_type = weights['Type']
            if 'Int8' in weight_type or 'INT8' in weight_type:
                quant_info['quantization_mode'] = 'INT8'
                quant_info['has_quantization'] = True
    
    return quant_info


def format_attention_info(layer_dict: Dict, metadata_dict: Dict, 
                         is_attention: bool, fusion_type: Optional[str],
                         quant_info: Dict) -> List[str]:
    """
    Format attention-specific information for display in tooltips.
    
    Args:
        layer_dict: The raw layer dictionary
        metadata_dict: Parsed metadata dictionary
        is_attention: Whether this is an attention layer
        fusion_type: Type of attention fusion (if any)
        quant_info: Quantization information dictionary
        
    Returns:
        List of formatted strings for display
    """
    info_lines = []
    
    # Add attention fusion information
    if is_attention and fusion_type:
        info_lines.append(f"🔥 Attention Fusion: {fusion_type}")
    
    # Add TacticName if present (important for understanding implementation)
    if 'TacticName' in layer_dict:
        tactic = layer_dict['TacticName']
        # Truncate very long tactic names
        if len(tactic) > 80:
            tactic = tactic[:77] + "..."
        info_lines.append(f"Tactic: {tactic}")
    
    # Add quantization information
    if quant_info['has_quantization']:
        quant_line = "⚡ Quantization: "
        if quant_info['is_qdq']:
            quant_line += "QDQ "
        if quant_info['quantization_mode']:
            quant_line += quant_info['quantization_mode']
        if quant_info['activation_range']:
            min_val, max_val = quant_info['activation_range']
            quant_line += f" (range: [{min_val:.2f}, {max_val:.2f}])"
        info_lines.append(quant_line)
    
    # Add precision information
    if quant_info['precision']:
        info_lines.append(f"Precision: {quant_info['precision']}")
    
    # Add parsed metadata
    if metadata_dict:
        info_lines.append("--- Metadata ---")
        for key, value in sorted(metadata_dict.items()):
            if value:
                info_lines.append(f"{key}: {value}")
            else:
                info_lines.append(key)
    
    return info_lines


def get_layer_implementation_details(layer_dict: Dict) -> Dict[str, any]:
    """
    Extract comprehensive implementation details from a layer.
    
    This is a convenience function that combines all the parsing functions
    to provide a complete picture of the layer's implementation.
    
    Args:
        layer_dict: The raw layer dictionary
        
    Returns:
        Dictionary containing all parsed information
    """
    metadata_str = layer_dict.get('Metadata')
    tactic_name = layer_dict.get('TacticName')
    layer_type = layer_dict.get('LayerType', '')
    layer_name = layer_dict.get('Name', '')
    
    metadata_dict = parse_metadata(metadata_str)
    is_attention, fusion_type = detect_attention_fusion(tactic_name, layer_type, layer_name)
    quant_info = parse_quantization_info(layer_dict)
    
    return {
        'metadata': metadata_dict,
        'is_attention': is_attention,
        'fusion_type': fusion_type,
        'quantization': quant_info,
        'tactic_name': tactic_name,
        'layer_type': layer_type,
    }
