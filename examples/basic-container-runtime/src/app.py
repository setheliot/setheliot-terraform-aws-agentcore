"""
AWS STRANDS Agent with BedrockAgentCoreApp
This agent uses the STRANDS framework with BedrockAgentCoreApp to provide mathematical calculation and weather assistance.
"""

import os
import json
import logging
import uuid
from datetime import datetime, timezone
import boto3
from strands import Agent, tool
from strands_tools import calculator
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands.models import BedrockModel

# Configure logging
log_level = os.environ.get('LOG_LEVEL', 'INFO')
logging.basicConfig(
    level=getattr(logging, log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('bedrock-agent-runtime')

# Parse JSON resources from environment
try:
    runtimes = json.loads(os.environ.get("RUNTIMES", "{}"))
    memories = json.loads(os.environ.get("MEMORIES", "{}"))
    gateways = json.loads(os.environ.get("GATEWAYS", "{}"))
    browsers = json.loads(os.environ.get("BROWSERS", "{}"))
except json.JSONDecodeError as e:
    logger.error(f"Error parsing JSON from environment: {e}")
    runtimes = {}
    memories = {}
    gateways = {}
    browsers = {}

# Log loaded resources
logger.info("Available runtimes: %s", list(runtimes.keys()))
logger.info("Available memories: %s", list(memories.keys()))
logger.info("Available gateways: %s", list(gateways.keys()))
logger.info("Available browsers: %s", list(browsers.keys()))

# Resolve resource IDs by stable logical name (the key in var.memories /
# var.browsers). The "-XYZ" suffix on the AWS-assigned ID changes per
# deploy; the logical key does not.
agentcore_data = boto3.client("bedrock-agentcore")
MEMORY_ID  = memories.get("semantic_memory", {}).get("id")
BROWSER_ID = browsers.get("web_browser", {}).get("id")
if MEMORY_ID:
    logger.info("Memory event writes enabled: %s", MEMORY_ID)
else:
    logger.info("No memory configured; event writes disabled")
if BROWSER_ID:
    logger.info("Browse tool enabled: %s", BROWSER_ID)
else:
    logger.info("No browser configured; browse tool disabled")

# Initialize the BedrockAgentCoreApp
app = BedrockAgentCoreApp()

# Create a custom weather tool


@tool
def weather():
    """Get weather information"""
    # Dummy implementation - in production, this would call a weather API
    logger.info("Weather tool called")
    return "It's sunny with a temperature of 72°F (22°C). Perfect weather for outdoor activities!"

# Create a custom greeting tool


@tool
def greeting(name: str = "there"):
    """Generate a personalized greeting"""
    logger.info(f"Greeting tool called with name: {name}")
    return f"Hello, {name}! Welcome to the Bedrock Agent Runtime."


@tool
def browse(url: str) -> str:
    """Open a URL in a managed browser session and return the visible page text.

    Use this when the user asks to read, summarize, or extract information
    from a specific web page. The browser is sandboxed and managed by
    AgentCore; this function starts a session, navigates, grabs text, and
    stops the session.
    """
    if not BROWSER_ID:
        return "Browser is not configured for this runtime."

    # Imports kept local so module import doesn't cost the playwright load
    # when the tool isn't used.
    from bedrock_agentcore.tools.browser_client import BrowserClient
    from playwright.sync_api import sync_playwright

    logger.info("Browse tool called with url=%s", url)
    region = os.environ.get("AWS_REGION", "us-east-1")
    # BrowserClient in this SDK version is not a context manager — manage
    # session lifecycle explicitly with try/finally.
    client = BrowserClient(region=region)
    session_started = False
    try:
        logger.info("browse: BrowserClient created; calling start(identifier=%s)", BROWSER_ID)
        start_resp = client.start(identifier=BROWSER_ID)
        session_started = True
        logger.info("browse: start returned: %r", start_resp)
        ws_url, headers = client.generate_ws_headers()
        logger.info("browse: ws_url=%s headers_keys=%s",
                    ws_url, list(headers.keys()) if headers else None)
        with sync_playwright() as pw:
            logger.info("browse: connecting over CDP")
            chromium = pw.chromium.connect_over_cdp(ws_url, headers=headers)
            logger.info("browse: CDP connected; contexts=%d", len(chromium.contexts))
            ctx = chromium.contexts[0] if chromium.contexts else chromium.new_context()
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            logger.info("browse: navigating to %s", url)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=30000)
            logger.info("browse: goto returned status=%s final_url=%s title=%r",
                        resp.status if resp else None, page.url, page.title())
            text = page.inner_text("body")
            logger.info("browse: extracted %d chars; first 300=%r", len(text), text[:300])
            chromium.close()
            result = text[:4000]
            logger.info("browse: returning %d chars to agent", len(result))
            return result
    except Exception as e:
        logger.exception("Browse tool failed for url=%s", url)
        return f"Browse failed: {type(e).__name__}: {e}"
    finally:
        if session_started:
            try:
                client.stop()
                logger.info("browse: BrowserClient session stopped")
            except Exception:
                logger.exception("browse: error stopping BrowserClient session")


# Configure the Bedrock model
model_id = os.environ.get("MODEL_ID", "global.anthropic.claude-sonnet-4-5-20250929-v1:0")
model = BedrockModel(
    model_id=model_id,
    additional_request_fields={
        "temperature": 0.1,  # Lower temperature for more consistent results
        "max_tokens": 500,
    }
)

# Create the agent with the model and tools
agent = Agent(
    model=model,
    tools=[calculator, weather, greeting, browse],
    system_prompt="You're a helpful assistant. You can do simple math calculations, tell the weather, provide personalized greetings, and browse web pages."
)


@app.entrypoint
def bedrock_agent_runtime(payload):
    """
    Invoke the agent with a payload
    This is the main entrypoint for the Runtime
    """
    # Log the full payload for debugging
    logger.info(f"Received payload: {json.dumps(payload)}")

    # Extract the prompt from the payload
    user_input = payload.get("prompt", "")

    # Log the input for debugging
    logger.info(f"User input: {user_input}")

    # Process the message through the agent
    response = agent(user_input)

    # Extract the text content from the response and return it as a plain string
    # The response structure is: response.message['content'][0]['text']
    text_response = "No response generated"
    if response and hasattr(response, 'message'):
        content = response.message.get('content', [])
        if content and len(content) > 0:
            text_response = content[0].get('text', text_response)
            logger.info(f"Returning response: {text_response}")
    else:
        logger.warning("No valid response from agent")

    if MEMORY_ID:
        actor_id   = payload.get("actor_id", "default-user")
        session_id = payload.get("session_id", str(uuid.uuid4()))
        try:
            resp = agentcore_data.create_event(
                memoryId=MEMORY_ID,
                actorId=actor_id,
                sessionId=session_id,
                eventTimestamp=datetime.now(timezone.utc),
                payload=[
                    {"conversational": {"role": "USER",      "content": {"text": user_input}}},
                    {"conversational": {"role": "ASSISTANT", "content": {"text": text_response}}},
                ],
                clientToken=str(uuid.uuid4()),
            )
            logger.info("Wrote memory event: %s", resp["event"]["eventId"])
        except Exception as e:
            logger.error("Failed to write memory event: %s", e)

    return text_response


if __name__ == "__main__":
    # Run the app without any parameters - BedrockAgentCoreApp handles defaults
    logger.info("Starting Bedrock Agent Runtime with STRANDS framework")
    app.run()
