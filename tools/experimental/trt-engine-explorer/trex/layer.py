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
TensorRT Engine Exploration API - Layer
"""


from .activations import *
from .attention_utils import (
    parse_metadata,
    detect_attention_fusion,
    parse_quantization_info,
    format_attention_info,
    get_layer_implementation_details
)
from typing import Dict, List, Optional, Tuple
import numpy as np


class Layer:
    def __init__(self, raw_dict: Dict):
        self.raw_dict = raw_dict
        self.name = raw_dict['Name']
        try:
            self.type = raw_dict['ParameterType']
        except KeyError:
            self.type = raw_dict['LayerType']
        try:
            self.metadata = raw_dict['Metadata']
        except KeyError:
            self.metadata = None
        self.subtype = raw_dict['LayerType']
        self.inputs = [Activation(tensor) for tensor in raw_dict['Inputs']]
        self.outputs = [Activation(tensor) for tensor in raw_dict['Outputs']]
        self.outputs_size_bytes = np.sum([i.size_bytes for i in self.outputs])
        if self.inputs:
            self.precision = self.inputs[0].precision
            self.inputs_size_bytes = np.sum([i.size_bytes for i in self.inputs])
        else:
            self.inputs_size_bytes = 0
            self.precision = None

        self.total_io_size_bytes = self.inputs_size_bytes + self.outputs_size_bytes
        self._parse_weights()
        self.total_footprint_bytes = self.total_io_size_bytes + self.weights_size
        
        # Cache for parsed implementation details
        self._implementation_details = None

    def _parse_constant(const):
        cnt = const['Count']
        data_type = const['Type']
        try:
            data_size = dict(
                {"Int8": 1, "Half": 2, "Float": 4, "Int32": 4})[data_type]
        except KeyError:
            # Backward compatbility.
            data_size = dict(
                {"Int8": 1, "FP16": 2, "FP32": 4, "Int32": 4})[data_type]
        return cnt, data_type, cnt * data_size

    def _parse_weights(self):
        try:
            self.weights_cnt, self.weights_type, self.weights_size = \
                Layer._parse_constant(self.raw_dict['Weights'])
        except KeyError:
            self.weights_cnt = 0
            self.weights_type = None
            self.weights_size = 0
        try:
            self.bias_cnt, self.bias_type, self.bias_size = \
                Layer._parse_constant(self.raw_dict['Bias'])
        except KeyError:
            self.bias_cnt = 0
            self.bias_type = None
            self.bias_size = 0
    
    @property
    def implementation_details(self) -> Dict:
        """
        Get comprehensive implementation details for this layer.
        Results are cached for performance.
        
        Returns:
            Dictionary containing metadata, attention info, quantization info, etc.
        """
        if self._implementation_details is None:
            self._implementation_details = get_layer_implementation_details(self.raw_dict)
        return self._implementation_details
    
    @property
    def is_attention_layer(self) -> bool:
        """
        Check if this layer implements attention operations.
        
        Returns:
            True if this is an attention layer
        """
        return self.implementation_details['is_attention']
    
    @property
    def attention_fusion_type(self) -> Optional[str]:
        """
        Get the type of attention fusion used (e.g., FlashAttention, Myelin-Fused).
        
        Returns:
            String describing the fusion type, or None if not an attention layer
        """
        return self.implementation_details['fusion_type']
    
    @property
    def quantization_info(self) -> Dict:
        """
        Get quantization information for this layer.
        
        Returns:
            Dictionary containing quantization mode, precision, ranges, etc.
        """
        return self.implementation_details['quantization']
    
    @property
    def parsed_metadata(self) -> Dict[str, str]:
        """
        Get parsed metadata as a dictionary.
        
        Returns:
            Dictionary of metadata key-value pairs
        """
        return self.implementation_details['metadata']

    def tooltip(self):
        """
        Generate a tooltip string for this layer with enhanced information
        about attention fusion, quantization, and metadata.
        
        Returns:
            Formatted tooltip string with \n separators for display
        """
        tip_lines = []
        
        # Get implementation details
        details = self.implementation_details
        
        # Add attention-specific information at the top if applicable
        attention_info = format_attention_info(
            self.raw_dict,
            details['metadata'],
            details['is_attention'],
            details['fusion_type'],
            details['quantization']
        )
        
        if attention_info:
            tip_lines.extend(attention_info)
            tip_lines.append("--- Layer Details ---")
        
        # Add standard layer information
        # Exclude certain keys that are too verbose or redundant
        excluded_keys = {
            'InputRegions', 'OutputRegions', 'Inputs', 'Outputs',
            'ParameterType', 'LayerName', 'Metadata'  # Metadata is parsed separately
        }
        
        for key, value in sorted(self.raw_dict.items()):
            if key not in excluded_keys:
                # Special handling for TacticName - already shown in attention info
                if key == 'TacticName' and attention_info:
                    continue
                
                # Format the value for better readability
                value_str = str(value)
                if len(value_str) > 100:
                    value_str = value_str[:97] + "..."
                
                tip_lines.append(f"{key}: {value_str}")
        
        # Join with \n for tooltip display (double backslash for proper escaping)
        return "\\n".join(tip_lines)

    def __repr__(self):
        rep = f"Layer({self.name})"
        return rep


def fold_no_ops(layers: List, bindings: List) -> List:
    """Remove layers of type No-Op"""

    def consumers_producers_dict(layers) -> Dict[Activation, List[Layer]]:
        """Return a dictionary of consumer-layers per activation tensor"""
        consumers, producers = {}, {}
        for layer in layers:
            for loc, input in enumerate(layer.inputs):
                try:
                    consumers[input.name].append((layer.name, loc))
                except KeyError:
                    consumers[input.name] = [(layer.name, loc)]
            for loc, output in enumerate(layer.outputs):
                try:
                    producers[output.name].append((layer.name, loc))
                except KeyError:
                    producers[output.name] = [(layer.name, loc)]
        return consumers, producers

    def move_input(src: Layer, dst: Layer, loc: int=0):
        # Can safely assume src input port #0 because NoOp has only a single input.
        dst.inputs[loc] = src.inputs[0]

    def move_output(src: Layer, dst: Layer, loc: int=0):
        # Can safely assume src output port #0 because NoOp has only a single output.
        dst.outputs[loc] = src.outputs[0]

    def fold(no_op: Layer):
        try:
            successors = activation_consumers[no_op.outputs[0].name]
            for successor in successors:
                successor_name, successor_in_port = successor
                move_input(
                    src=no_op, dst=ret[successor_name], loc=successor_in_port)
        except KeyError:
            # A leaf NoOp layer: it's output is a binding so we need to move the
            # NoOp output to the output of the previous layer.
            if no_op.outputs[0].name in bindings :
                predecessors = activation_producers[no_op.inputs[0].name]
                for predecessor in predecessors:
                    predecessor_name, predecessor_out_port = predecessor
                    move_output(
                        src=no_op, dst=ret[predecessor_name], loc=predecessor_out_port)
            pass

    ret = {layer.name: layer for layer in layers}
    activation_consumers, activation_producers = consumers_producers_dict(layers)

    for layer in layers:
        if layer.type == 'NoOp':
            fold(layer)

    # Remove the No-Op layers from the final list.
    ret = [layer for layer in ret.values() if layer.type != 'NoOp']
    return ret
