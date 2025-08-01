from fastapi import FastAPI, Request
from pydantic import BaseModel
from app.question_generator import generate_questions
from app.scoring import calculate_transparency_score

app = FastAPI()

class ProductInput(BaseModel):
    description: str

@app.post("/generate-questions")
async def get_questions(data: ProductInput):
    questions = generate_questions(data.description)
    return {"questions": questions}

@app.post("/transparency-score")
async def get_score(data: ProductInput):
    score = calculate_transparency_score(data.description)
    return {"score": score}
