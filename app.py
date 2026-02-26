import gradio as gr
import torch
from diffusers import StableDiffusionPipeline

SPORTS_KEYWORDS = [
    "football", "soccer", "cricket", "basketball",
    "tennis", "athlete", "stadium", "match",
    "goal", "bat", "ball", "race", "olympics",
    "sprint", "marathon", "wicket", "pitch"
]

def is_sports_prompt(prompt):
    prompt = prompt.lower()
    return any(word in prompt for word in SPORTS_KEYWORDS)

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

def generate_image(prompt):
    if not is_sports_prompt(prompt):
        return "❌ Only sports-related prompts are allowed.", None

    image = pipe(
        f"High action sports photography, {prompt}, ultra realistic, stadium lighting"
    ).images[0]

    return "✅ Sports image generated", image

with gr.Blocks() as demo:
    gr.Markdown("# 🏟 Sports Image Generator (Single Use Case)")
    gr.Markdown("Only sports-related image generation is supported.")

    prompt = gr.Textbox(label="Describe the sports scene")
    status = gr.Textbox(label="Status")
    output = gr.Image()

    btn = gr.Button("Generate Image")
    btn.click(generate_image, inputs=prompt, outputs=[status, output])

demo.launch()
