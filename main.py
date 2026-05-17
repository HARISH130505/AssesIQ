"""
FastAPI application entry point.
Stateless endpoint processing for the SHL conversational recommendation engine.
"""

import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import ChatRequest, ChatResponse, HealthResponse
from agent import AssesIQAgent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AssesIQ API",
    description="Stateless Conversational Recommendation Engine for SHL Assessments",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent singleton
agent = AssesIQAgent()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint required by the evaluator."""
    return HealthResponse(status="ok")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Main chat endpoint.
    Stateless processing: The entire history must be provided in `request.messages`.
    """
    try:
        response = await agent.chat(request)
        return response
    except Exception as e:
        logger.error(f"Error in /chat endpoint: {e}")
        # Always return a valid schema, even on failure
        return ChatResponse(
            reply="An internal system error occurred. Please try again.",
            recommendations=[],
            end_of_conversation=False
        )

if __name__ == "__main__":
    import uvicorn
    from config import settings
    
    uvicorn.run(
        "main:app", 
        host=settings.HOST, 
        port=settings.PORT, 
        reload=True
    )
