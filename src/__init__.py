"""
Пакет для чат-бота с трансформерами
"""

from .data_loader import CornellDataLoader
from .dataset import DialogueDataset, Collator
from .trainer import ChatBotTrainer
from .chatbot import ChatBot

__all__ = [
    'CornellDataLoader',
    'DialogueDataset',
    'Collator',
    'ChatBotTrainer',
    'ChatBot'
]