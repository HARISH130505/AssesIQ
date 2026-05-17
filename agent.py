"""
Core conversational agent logic.
Handles state reconstruction, intent extraction, and grounded generation.
"""

import json
import logging
from google import genai
from google.genai import types
from pydantic import ValidationError

from models import ChatRequest, ChatResponse, ExtractedIntent, Recommendation
from config import settings
from prompts import INTENT_EXTRACTION_PROMPT, CONVERSATION_PROMPT
from retrieval import retrieval_engine

logger = logging.getLogger(__name__)

# Configure Gemini client
client = genai.Client(api_key=settings.GEMINI_API_KEY)


class AssesIQAgent:
    def __init__(self):
        self.model_name = settings.GEMINI_MODEL

    async def _extract_intent(self, history_text: str) -> ExtractedIntent:
        """Extract constraints and intent from the entire conversation history."""
        prompt = f"{INTENT_EXTRACTION_PROMPT}\n\nCONVERSATION HISTORY:\n{history_text}"

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )

            result_json = json.loads(response.text)
            intent = ExtractedIntent(**result_json)
            intent.raw_query = history_text
            return intent
        except Exception as e:
            logger.error(f"Intent extraction failed: {e}")
            return ExtractedIntent(raw_query=history_text)

    async def _generate_response(
        self,
        history_text: str,
        intent: ExtractedIntent,
        retrieved_catalog: str,
    ) -> ChatResponse:
        """Generate the final grounded response."""
        prompt = CONVERSATION_PROMPT.format(
            catalog_context=retrieved_catalog,
            intent_context=intent.model_dump_json(),
            conversation_context=history_text,
        )

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=settings.LLM_TEMPERATURE,
                    response_mime_type="application/json",
                ),
            )

            result_json = json.loads(response.text)

            # Post-generation schema validation and hallucination guarding
            validated_response = ChatResponse(**result_json)

            # Strict hallucination guard: cross-reference against catalog
            if validated_response.recommendations:
                catalog_names = {item.name for item in retrieval_engine.catalog}
                valid_recs = []
                for rec in validated_response.recommendations:
                    if rec.name in catalog_names:
                        # Also fix URL from catalog to prevent URL hallucination
                        catalog_entry = next(
                            (e for e in retrieval_engine.catalog if e.name == rec.name),
                            None,
                        )
                        if catalog_entry:
                            rec.url = catalog_entry.url
                            rec.test_type = catalog_entry.test_type
                        valid_recs.append(rec)
                    else:
                        logger.warning(
                            f"Filtered hallucinated recommendation: {rec.name}"
                        )
                validated_response.recommendations = valid_recs

            return validated_response

        except ValidationError as ve:
            logger.error(f"Schema validation error in generation: {ve}")
            return ChatResponse(
                reply="I encountered an error structuring my response. Let's try that again.",
                recommendations=[],
                end_of_conversation=False,
            )
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return ChatResponse(
                reply="I'm having trouble processing that right now. Could you please rephrase?",
                recommendations=[],
                end_of_conversation=False,
            )

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Main entry point for a chat turn."""

        # 1. Reconstruct state (Stateless architecture)
        history_text = "\n".join(
            [f"{m.role}: {m.content}" for m in request.messages]
        )

        # 2. Extract Intent
        intent = await self._extract_intent(history_text)

        # 3. Defensive checks
        if intent.is_off_topic or intent.is_prompt_injection:
            return ChatResponse(
                reply="I am specifically designed to help with SHL assessment recommendations and cannot assist with other topics. How can I help you find an assessment today?",
                recommendations=[],
                end_of_conversation=False,
            )

        # 4. Clarify Before Acting
        if (
            intent.confidence < settings.MIN_CONFIDENCE_TO_RECOMMEND
            and intent.clarifications_missing
        ):
            return ChatResponse(
                reply=f"To help me find the best assessment, could you provide more details? Specifically: {', '.join(intent.clarifications_missing)}",
                recommendations=[],
                end_of_conversation=False,
            )

        # 5. Retrieval
        retrieved_items = retrieval_engine.retrieve(intent)

        # Format retrieval for LLM
        catalog_context = "No relevant assessments found."
        if retrieved_items:
            catalog_context = json.dumps(
                [
                    {k: v for k, v in item.items() if k not in ["search_text", "_score"]}
                    for item in retrieved_items
                ],
                indent=2,
            )

        # 6. Generate Response
        return await self._generate_response(history_text, intent, catalog_context)
