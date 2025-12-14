# Чат-бот с трансформерами - Лабораторная работа

## Описание проекта

Fine-tuning предобученной трансформерной модели на датасете Cornell Movie Dialogs.

## Структура проекта

chatbot-project/
│
├── data/
│   ├── cornell_movie_dialogs/
│   │   ├── movie_characters.metadata.tsv
│   │   ├── movie_conversations.tsv
│   │   ├── movie_lines.tsv
│   │   └── movie_titles_metadata.tsv
│   └── processed/
│       └── dialogues.pkl
│
├── models/
│   ├── trained/
│   └── pretrained/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── dataset.py
│   ├── trainer.py
│   ├── chatbot.py
│   ├── config.py
│   └── utils.py
│
├── scripts/
│   ├── download_data.py
│   ├── train_model.py
│   └── test_chatbot.py
│
├── main.py
├── requirements.txt
├── config.yaml
└── README.md


## Установка

1. Клонируйте репозиторий
2. Установите зависимости:

```bash
pip install -r requirements.txt
```
