import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=['-m', 'mcp_k8s.server'])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listing = await session.list_tools()
            for tool in listing.tools:
                print(tool.name, '-', (tool.description or '').strip().splitlines()[0])
            result = await session.call_tool('list_pods', {'namespace': 'default'})
            print(result.content[0].text)


asyncio.run(main())
