from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from aiohttp.test_utils import TestClient, TestServer

from scripts.play_demo import director_app


class DemoRelayTests(IsolatedAsyncioTestCase):
    async def test_only_authenticated_requests_reach_the_director(self):
        relay = SimpleNamespace(propose=AsyncMock(return_value={"proposal": None}))
        hints = {"left": {"landmark": "glass door"}}
        app = director_app(relay, hints, "Bearer test-token")
        async with TestClient(TestServer(app)) as client:
            rejected = await client.post("/propose", json={})
            self.assertEqual(rejected.status, 401)
            relay.propose.assert_not_awaited()

            headers = {"Authorization": "Bearer test-token"}
            invalid = await client.post("/propose", json=[], headers=headers)
            self.assertEqual(invalid.status, 400)
            relay.propose.assert_not_awaited()

            payload = {"model_id": "test", "context": {}}
            accepted = await client.post("/propose", json=payload, headers=headers)
            self.assertEqual(accepted.status, 200)
            self.assertEqual(await accepted.json(), {"proposal": None})
            relay.propose.assert_awaited_once_with("demo", payload, hints=hints)
