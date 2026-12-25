# MEPhI-LLM-Session-Project-AI-Stylist

## Задача

Сделать ассистента-стилиста: запрос на естественном языке → несколько образов из каталога Naitii.

- Каталог: `students_homework/data/search_kaggle/catalog.csv` (freeze 2026-09-02; `product_id`, `title`, `photo`).
- Реализация: Gradio или ноутбук. LLM любой (GigaChat, VseLLM, локальная). Tools/RAG — по желанию.
- На экран: 1–3 образа, у каждого реальные `product_id` из каталога (не выдуманные).

Checklist (всё или fail):

- Runs — открывается и отрабатывает один запрос без падения.
- Catalog ids — в ответе id из `catalog.csv`.
- Not empty — не пустой текст и не пустой список товаров.
- 5 min — укладывается в слот демо.

## Что реализовано

- Gradio-приложение с полем ввода запроса и галереей образов.
- LLM-клиент формирует структуру образа: `top`, `bottom`, `shoes`.
- Поиск по каталогу: BM25 + TF-IDF + Learning-to-Rank (LTR) модель.
- Лемматизация запроса и каталога.
- Кэш порядка товаров для стабильной выдачи.
- Галерея строится из реальных `product_id` каталога.
- Ноутбук обучения LTR-модели: [train_model.ipynb](notebook%2Ftrain_model.ipynb)
- Ноутбук демонстрации интеграции компонентов: [components_demo.ipynb](notebook%2Fcomponents_demo.ipynb)

## Основные компоненты

- `main.py` — точка входа. Загружает данные, строит индексы, запускает Gradio-приложение.
- `src/app/` — инициализация каталога, поиск, сборка галереи, CSS.
- `src/llm/integration.py` — клиент LLM.
- `src/ltr/` — обучение и предсказание LTR-модели, ранжирование.
- `src/preprocessing/lemmatization.py` — лемматизация.
- `notebook/components_demo.ipynb` — демонстрация интеграции компонентов.
- `notebook/train_model.ipynb` — обучение модели.

## Настройка

Склонируйте репозиторий:

```shell
git clone https://github.com/AlekseiAgarkov/MEPhI-LLM-Session-Project-AI-Stylist.git
cd MEPhI-LLM-Session-Project-AI-Stylist
```

Установите uv: [Installing uv](https://docs.astral.sh/uv/getting-started/installation/)

Создайте окружение и установите зависимости (версии зафиксированы в `uv.lock`):

```shell
uv sync
```

Создайте файл `.env` в корне проекта:

```env
API_KEY=your_api_key
BASE_URL=your_base_url
DATA_PATH=students_homework/data/search_kaggle
ASSETS_PATH=assets
```

Убедитесь, что каталог `catalog.csv` доступен по пути из `DATA_PATH`.

Убедитесь, что файлы модели `ltr_model.txt` и `best_iter.json` находятся в `DATA_PATH/model/`.

## Запуск

```bash
python main.py
```

Откройте локальный адрес Gradio в браузере. Введите запрос, например: «Образ с шерстяным пальто на осень». Нажмите
«Создать образ».