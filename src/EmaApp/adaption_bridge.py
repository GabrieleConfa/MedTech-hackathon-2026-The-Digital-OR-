"""Unity command bridge. Run with python -m uvicorn adaption_bridge:app."""

import os
from typing import Literal

from adaption import APIConnectionError, APIStatusError, Adaption
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError


DEMO_MODE = os.getenv("UNITY_DEMO_MODE") == "1"
app = FastAPI(title="Digital OR — local demo" if DEMO_MODE else "Digital OR — Unity commands",
              swagger_ui_parameters={"defaultModelsExpandDepth": -1})

# These IDs must match the objects in the Unity scene.
ObjectID = Literal["robot", "operating_table", "cart"]


class Request(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"text": "Show me the robot"}]})
    text: str = Field(min_length=1, max_length=1000)
    previous_text: str | None = Field(default=None, max_length=1000)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Focus(Arguments):
    target: ObjectID


class Distance(Arguments):
    source: ObjectID = Field(alias="from")
    to: ObjectID


class Clarify(Arguments):
    message: str = Field(min_length=1, max_length=500)


ACTIONS = {
    "focus_object": (Focus, "Frame one object with the virtual camera."),
    "show_distance": (Distance, "Show the distance between two distinct scene objects."),
    "clarify": (Clarify, "Ask for missing information or explain available actions."),
}

TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description, "parameters": arguments.model_json_schema()
    }}
    for name, (arguments, description) in ACTIONS.items()
]

INSTRUCTIONS = (
    "You interpret commands for a static operating room model. "
    "Choose one action. Available objects are robot, operating_table and cart. "
    "For an ambiguous distance, ask which two objects the user means. "
    "Use clarify for unknown objects or unsupported actions. Do not invent distances. "
    "Write clarification messages in English."
)


def demo_command(request: Request):
    """Return predictable actions for the Unity client during offline testing."""
    text = " ".join(request.text.casefold().split()).rstrip("?.!")
    previous = " ".join((request.previous_text or "").casefold().split()).rstrip("?.!")
    if text == "how far is the robot":
        return {"action": "clarify", "message": "From the operating table or the cart?"}
    if text == "show me the robot":
        return {"action": "focus_object", "target": "robot"}
    distances = {
        "how far is the robot from the operating table": "operating_table",
        "how far is the robot from the cart": "cart",
    }
    if previous == "how far is the robot":
        distances.update({"from the cart": "cart", "from the operating table": "operating_table"})
    if text in distances:
        return {"action": "show_distance", "from": "robot", "to": distances[text]}
    return {"action": "clarify", "message": "Try 'Show me the robot' or 'How far is the robot from the cart?'."}


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.post("/command")
def command(request: Request):
    if DEMO_MODE:
        return demo_command(request)
    model = os.getenv("ADAPTION_MODEL")
    if not model or not os.getenv("ADAPTION_API_KEY"):
        raise HTTPException(503, "Set ADAPTION_API_KEY and ADAPTION_MODEL in the server terminal.")

    messages = [{"role": "system", "content": INSTRUCTIONS}]
    if request.previous_text:
        messages.append({"role": "user", "content": request.previous_text})
    messages.append({"role": "user", "content": request.text})

    try:
        with Adaption(timeout=45, max_retries=0) as client:
            response = client.chat.completions.create(
                model=model, messages=messages, tools=TOOLS, tool_choice="required",
                parallel_tool_calls=False,
            )
    except APIStatusError as error:
        raise HTTPException(error.status_code, f"Adaption returned HTTP {error.status_code}.") from error
    except APIConnectionError as error:
        raise HTTPException(503, "The connection to Adaption failed or timed out.") from error

    calls = response.choices[0].message.tool_calls if response.choices else None
    if not calls or len(calls) != 1 or calls[0].function.name not in ACTIONS:
        raise HTTPException(502, "Expected exactly one supported action from the model.")
    function = calls[0].function
    schema, _ = ACTIONS[function.name]
    try:
        arguments = schema.model_validate_json(function.arguments)
    except ValidationError as error:
        raise HTTPException(502, "The model returned invalid action arguments.") from error
    if isinstance(arguments, Distance) and arguments.source == arguments.to:
        raise HTTPException(502, "Choose two different objects to measure their distance.")
    return {"action": function.name, **arguments.model_dump(by_alias=True)}
