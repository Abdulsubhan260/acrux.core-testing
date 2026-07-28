import os
import asyncio
from dotenv import load_dotenv
import acruxcore

load_dotenv()

async def main():
    hub = acruxcore.AcruxCore()

    rendered = await hub.render_prompt(
        'rag-chat', 'production',
        {
            'context': 'Acrux Core is an LLM-ops platform for engineering teams.',
            'question': 'What is Acrux Core?'
        }
    )

    result = await hub.chat(model='rag-model', messages=rendered.messages)
    print(result.content)

asyncio.run(main())
