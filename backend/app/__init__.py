"""Smart Travel Agent backend package."""

import asyncio
import sys

if sys.platform == "win32":
    # psycopg3 async connection pools require SelectorEventLoop on Windows
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

__version__ = "0.1.0"
