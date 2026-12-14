"""FastAPI 应用装配。"""

from __future__ import annotations

import hashlib
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api import auth_router, chat_router, debug_router, health_router
from app.config import get_settings
from app.container import Container
from app.logging_setup import setup_logging

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _asset_version(filename: str) -> str:
    """按文件内容算一个短哈希，作为静态资源的版本号。

    **为什么必须有这个**：``/static/style.css`` 这种固定 URL 一旦被浏览器
    缓存，改了文件页面也不会变（实测踩过：样式改完重启服务，浏览器还在
    用旧 CSS，用户看到"打开还是原先的那种"）。FastAPI 的 StaticFiles
    不发 ``Cache-Control``，浏览器就走启发式缓存，刷新也不一定重取。

    用内容哈希而不是时间戳：内容没变时版本号不变，缓存继续有效；
    内容一改哈希就变，HTML 里的 ``?v=`` 跟着变，浏览器只能重新下载。
    """
    path = STATIC_DIR / filename
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    except FileNotFoundError:
        return "0"


def _render_index() -> str:
    """读取 index.html，并把 css/js 的引用补上内容哈希版本号。

    在服务端做替换而不是写死在 HTML 里：写死就得每次改样式手动改版本号，
    迟早会忘记，然后又回到"改了没生效"的老问题上。
    """
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    def _stamp(match: re.Match[str]) -> str:
        attr, filename = match.group(1), match.group(2)
        return f'{attr}="/static/{filename}?v={_asset_version(filename)}"'

    # 同时匹配 href="/static/x.css" 和 src="/static/x.js"，
    # 已经带 ?v= 的不会被重复追加（正则要求结尾是引号）。
    return re.sub(r'(href|src)="/static/([^"?]+)"', _stamp, html)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    logger.info(
        "启动 %s v%s | model=%s/%s | memory=%s | risk_threshold=%.2f",
        settings.app_name,
        __version__,
        settings.model_provider,
        settings.model_name,
        settings.memory_backend,
        settings.risk_threshold,
    )
    app.state.container = Container(settings)
    await app.state.container.setup_storage()
    await app.state.container.setup_vector_store()
    # 向量模型在后台预热：否则"重启后第一条真实对话"要独自承担 20–30 秒加载
    app.state.container.start_embedder_warmup()
    logger.info("容器就绪，开始接受请求")
    yield
    await app.state.container.close()
    logger.info("服务已停止")


def create_app() -> FastAPI:
    """构建 FastAPI 实例。"""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "中学积极心理陪伴智能体：4 WORKERS 编排 / 情绪轨迹 / "
            "按需资源建议 / 高危固定上报流程"
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(chat_router)
    app.include_router(debug_router)
    # 静态资源走自定义类，强制浏览器**每次都回源校验**。
    # 不能用默认 StaticFiles：它不发 Cache-Control，浏览器会按启发式规则
    # 自己定一个很长的缓存期，导致改完样式刷新也不生效。
    # 这里配 no-cache + ETag，浏览器带 If-None-Match 来问，没变就 304，
    # 变了就 200 拿新的 —— 既不会拿到旧文件，也不会重复传大文件。
    class _NoCacheStatic(StaticFiles):
        async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
            response = await super().get_response(path, scope)
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
            return response

    app.mount("/static", _NoCacheStatic(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def home() -> HTMLResponse:
        # 每次请求都重新渲染并带上当前内容哈希：改了 css/js，这里出来的
        # 版本号就变，浏览器只能重新下载，不会继续用缓存里的旧文件。
        return HTMLResponse(
            _render_index(),
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    @app.get("/debug/memory", include_in_schema=False)
    async def debug_memory_page() -> FileResponse:
        """短期记忆调试页（与 /api/debug/* 共用同一个开关）。"""
        if not get_settings().debug_api_enabled:
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(STATIC_DIR / "debug-memory.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        """兼容浏览器自动请求的 favicon 路径。"""
        return Response(status_code=204)

    return app


app = create_app()


__all__ = ["app", "create_app"]
