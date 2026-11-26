"""ngdiscrepancy: an agent-based model of gonorrhoea (NG) and chlamydia (CT) transmission with simulated
vaccine trials and observational studies of 4CMenB."""

from .config import behaviour_rates, load_config, make_config
from .model import Model, draw_protection

__all__ = ["Model", "behaviour_rates", "draw_protection", "load_config", "make_config"]
