"""
Initialization module for the ComfyUI custom node package.

This module exports the necessary class and name mappings required by ComfyUI 
to discover and load custom nodes. It acts as the entry point for the extension.

Attributes:
    NODE_CLASS_MAPPINGS (dict): A dictionary mapping internal node names 
        to their respective classes.
    NODE_DISPLAY_NAME_MAPPINGS (dict): A dictionary mapping internal node 
        names to their user-facing display names in the UI.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./js"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
