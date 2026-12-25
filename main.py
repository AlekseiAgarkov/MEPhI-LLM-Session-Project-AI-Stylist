import logging
import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from src.app.images import build_gallery_rows
from src.app.initialization import init_catalog, init_cache_order, load_css
from src.app.search import Searcher
from src.llm.integration import Client
from src.ltr.prediction import LTRPredictor
from src.ltr.ranking import fit_bm25, fit_tfidf
from src.preprocessing.lemmatization import Lemmatizer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

if __name__ == '__main__':
    load_dotenv()

    data_p = Path(os.getenv("DATA_PATH"))

    logger.info("Loading data...")
    catalog_df, catalog_index, catalog_tokens = init_catalog(data_p)
    gallery_css = load_css(Path(os.getenv("ASSETS_PATH")))

    logger.info("Initializing cache...")
    cache_order = init_cache_order()

    logger.info("Loading model...")
    model = LTRPredictor(model_path=data_p / "model" / "ltr_model.txt",
                         best_iter_path=data_p / "model" / 'best_iter.json')

    logger.info("Building indices...")
    corpus_bm25 = fit_bm25(corpus_df=catalog_df, col='doc_lemma')

    tfidf_vectorizer = fit_tfidf(
        corpus_df=catalog_df,
        col='doc_lemma',
        ngram_range=(1, 3),
        min_df=2,
        max_features=200000)

    X_cat = tfidf_vectorizer.transform(catalog_df['doc_lemma'])

    logger.info("Initializing lemmatizer...")
    lemmatizer = Lemmatizer()

    logger.info("Initializing Search Engine...")
    searcher = Searcher(
        model=model,
        nlp=lemmatizer.nlp,
        corpus_bm25=corpus_bm25,
        tfidf_vectorizer=tfidf_vectorizer,
        corpus_tfidf=X_cat,
        corpus_df=catalog_df,
        catalog_index=catalog_index,
        catalog_tokens=catalog_tokens,
        cache_order=cache_order,
        id_col='product_id',
        candidate_pool_k=150,
        k=90)

    logger.info("Initializing client...")
    llm_client = Client(api_key=os.getenv("API_KEY"),
                        base_url=os.getenv("BASE_URL"))


    def run(customer_input):
        logger.info(f"Fetching examples ...")
        catalog_examples = searcher.build_catalog_examples(customer_input, examples=10)

        logger.info(f"Sending to LLM ...")
        styles = llm_client.call_llm(prompt=customer_input, catalog_examples=catalog_examples)

        logger.info(f"Searching `{styles['top']}`")
        top_df = searcher.pick_three(query=styles['top'])
        logger.info(f"Searching `{styles['bottom']}`")
        bottom_df = searcher.pick_three(query=styles['bottom'])
        logger.info(f"Searching `{styles['shoes']}`")
        shoes_df = searcher.pick_three(query=styles['shoes'])

        logger.info(f"Building gallery...")
        gallery = build_gallery_rows(top_df=top_df,
                                     bottom_df=bottom_df,
                                     shoes_df=shoes_df,
                                     cache_order=cache_order)
        return gallery


    with gr.Blocks() as demo:
        with gr.Column(scale=1, min_width=640):
            inp = gr.Textbox(
                label="Какой образ подобрать?",
                placeholder="Образ с шерстяным пальто на осень",
            )
            btn = gr.Button("Создать образ")
            gal = gr.Gallery(
                label="Образы",
                columns=3,
                height="auto",
                object_fit="contain",
                allow_preview=False,
                elem_classes="gallery-grid",
            )

        btn.click(run, inputs=inp, outputs=[gal])

    demo.launch(css=gallery_css)
