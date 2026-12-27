"""CPU-only semantic image to bead-pattern conversion."""

from app.pattern_converter.core import convert_png
from app.pattern_converter.models import ConverterConfig, PatternConversionError, PatternResult
from app.pattern_converter.palette import MardPalette, load_bundled_mard291
from app.pattern_converter.product_contract import build_pattern_result_payload

__all__ = [
    "ConverterConfig",
    "MardPalette",
    "PatternConversionError",
    "PatternResult",
    "convert_png",
    "build_pattern_result_payload",
    "load_bundled_mard291",
]
