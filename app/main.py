from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

ACK = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}


async def health(request):
    return JSONResponse({"status": "ok"})


async def decide(request):
    return JSONResponse(ACK)


app = Starlette(routes=[Route("/health", health), Route("/decide", decide, methods=["POST"])])
