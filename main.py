import json

from openai import OpenAI
from settings import Settings

from openai.types.responses import FunctionToolParam


settings = Settings()
client = OpenAI(
    api_key=settings.llm_api_key.get_secret_value(),
    base_url=str(settings.base_url),
)

INSTRUCTIONS = (
    "Ты помощник поддержки. Для проверки статуса используй "
    "get_order_status. Не выдумывай данные о заказах."
)

ORDERS = {
    "1001": {"status": "в пути", "delivery": "завтра"},
    "1002": {"status": "доставлен"},
}

# схема функции
order_tool: FunctionToolParam = {
        "type": "function",
        "name": "get_order_status",
        "description": "Получить статус заказа по его номеру.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "strict": True,
}

def get_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id)
    if order is None:
        return {"found": False, "order_id": order_id}
    return {"found": True, "order_id": order_id, **order}


first = client.responses.create(
    model=settings.model,
    instructions=INSTRUCTIONS,
    input="Где заказ 1001?",
    tools=[order_tool],
    parallel_tool_calls=False,
)

call = next(
    (item for item in first.output if item.type == "function_call"),
    None,
)

if call is None:
    print("Ответ без вызова инструмента:", first.output_text)
elif call.name != "get_order_status":
    raise RuntimeError(f"Неизвестный инструмент: {call.name}")
else:
    arguments = json.loads(call.arguments)
    data = get_order_status(arguments["order_id"])

    print("Модель запросила:", call.name, arguments)
    print("Python нашёл:", data)

    final = client.responses.create(
        model=settings.model,
        instructions=INSTRUCTIONS,
        previous_response_id=first.id,
        input=[{
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": json.dumps(data, ensure_ascii=False),
        }],
    )
    print("Бот:", final.output_text)