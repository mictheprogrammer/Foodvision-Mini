import gradio as gr
import os
import torch
from src.predict import predict
from src.model import create_effnetb2_model
from timeit import default_timer as timer
from typing import Tuple, Dict
from pathlib import Path
from functools import partial

class_names = ["pizza", "steak", "sushi"]

effnetb2, effnetb2_transforms = create_effnetb2_model(num_classes=len(class_names))

effnetb2.load_state_dict(
    torch.load(
        f="src/effnetb2_food_classifier.pt",
        map_location=torch.device("cpu"),
    )
)

example_list = [["examples/" + example] for example in os.listdir("examples")]


def pred_fn(img):
    return predict(effnetb2, img, effnetb2_transforms, class_names)


title = "Foodvision Mini"
description = "An EfficentnetB2 feature extractor model trained on 3 classes of food (pizza, steak and sushi)"
article = "First project :D"
demo = gr.Interface(
    fn=pred_fn,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Label(num_top_classes=3, label="Predictions"),
        gr.Number(label="Prediction time (seconds)"),
    ],
    title=title,
    description=description,
    examples=example_list,
    article=article,
)

demo.launch(debug=False, share=True)
