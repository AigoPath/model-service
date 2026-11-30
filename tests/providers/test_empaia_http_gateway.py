"""Check AppService HTTP shapes, converters and publishers over the SDK, and uncertain outcomes."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from components import EmpaiaGatewayError, EmpaiaInput, EmpaiaOutput, PrimitiveType
from components.providers.empaia.converters.rectangle import Rectangle
from components.providers.empaia.converters.wsi import Wsi
from components.providers.empaia.publishers.continuous_pixelmap import (
    ContinuousPixelmap,
)
from components.providers.empaia.publishers.primitive import primitive_body
from components.value_types import regions
from components.value_types.scores import FORMAT, ScoreGrid
from components.value_types.scores import write as write_score_grid
from model_service.providers.empaia.app_service.gateway import JobMode
from model_service.providers.empaia.app_service.http import HttpEmpaiaGateway
from tests.support.empaia_fixtures import PIXELMAP_ID, SLIDE_ID, created, slide_data


RECTANGLE = Rectangle(Rectangle.Options())


# Six levels from 384x256, each half the size of the one before.
SLIDE = {
    "id": SLIDE_ID,
    "extent": {"x": 384, "y": 256, "z": 1},
    "num_levels": 6,
    "pixel_size_nm": {"x": 250.0, "y": 250.0},
    "tile_extent": {"x": 256, "y": 256, "z": 1},
    "levels": [
        {
            "extent": {"x": 384 >> level, "y": 256 >> level, "z": 1},
            "downsample_factor": float(2**level),
        }
        for level in range(6)
    ],
    "format": "test",
    "tissue": None,
    "stain": None,
}


class HttpEmpaiaGatewayTests(unittest.IsolatedAsyncioTestCase):
    """Exercise AppService HTTP shapes, input materialization, and uncertain publication outcomes."""

    async def appservice(self, transport: httpx.MockTransport) -> str:
        """Serve HTTP response fixtures over loopback and return the server's URL."""
        errors = []

        async def handle(request: web.Request) -> web.Response:
            external_request = httpx.Request(
                request.method,
                str(request.url),
                headers=request.headers,
                content=await request.read(),
            )
            try:
                response = await transport.handle_async_request(external_request)
            except httpx.TransportError:
                assert request.transport is not None
                request.transport.close()
                return web.Response()
            except Exception as error:
                errors.append(error)
                return web.Response(status=500)
            return web.Response(
                status=response.status_code,
                headers=response.headers,
                body=response.content,
            )

        self.addCleanup(self.assertEqual, errors, [])
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handle)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return str(server.make_url("/"))

    async def test_invalid_rectangle_geometry_is_a_safe_integration_error(self) -> None:
        """Verify invalid rectangle geometry is a safe integration error."""
        for coordinate in [float("nan"), float("inf"), True, "10"]:
            with self.subTest(coordinate=coordinate), TemporaryDirectory() as directory:

                def handle(
                    request: httpx.Request, coordinate: object = coordinate
                ) -> httpx.Response:
                    """Return scenario-specific mock HTTP responses and record or assert requests for this gateway test."""
                    if request.url.path.endswith("/direct-access"):
                        return httpx.Response(404)
                    if request.url.path.endswith("/inputs/slide"):
                        return httpx.Response(
                            200,
                            json=slide_data(1200, 600),
                        )
                    return httpx.Response(
                        200,
                        content=json.dumps(
                            {
                                "upper_left": [coordinate, 20],
                                "width": 100,
                                "height": 50,
                            }
                        ),
                    )

                gateway = HttpEmpaiaGateway(
                    await self.appservice(httpx.MockTransport(handle)),
                    "job-1",
                    "credential",
                )
                try:
                    with self.assertRaises(EmpaiaGatewayError) as raised:
                        await RECTANGLE.materialize(
                            gateway, EmpaiaInput("roi", "slide"), Path(directory)
                        )
                    self.assertFalse(raised.exception.retryable)
                    self.assertEqual(list(Path(directory).iterdir()), [])
                finally:
                    await gateway.close()

    async def slide_error(self, handle: httpx.MockTransport) -> EmpaiaGatewayError:
        """Materialize a slide against the transport and return the failure."""
        gateway = HttpEmpaiaGateway(
            await self.appservice(handle),
            "job-1",
            "credential",
        )
        try:
            with (
                TemporaryDirectory() as directory,
                self.assertRaises(EmpaiaGatewayError) as raised,
            ):
                await Wsi(Wsi.Options()).materialize(
                    gateway, EmpaiaInput("slide"), Path(directory)
                )
        finally:
            await gateway.close()
        return raised.exception

    async def test_a_failed_direct_access_request_is_retryable(self) -> None:
        """Verify an outage of the direct-access route does not fail the job for good."""

        def dropped(request: httpx.Request) -> httpx.Response:
            """Drop the connection."""
            raise httpx.ConnectError("dropped", request=request)

        for handle in (lambda _request: httpx.Response(503), dropped):
            with self.subTest(handle=handle.__name__):
                error = await self.slide_error(httpx.MockTransport(handle))

                self.assertTrue(error.retryable)

    async def test_a_404_of_the_direct_access_route_means_no_path(self) -> None:
        """Verify the route's 404, asked with the job's credential, gives no path."""

        def handle(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["Authorization"], "Bearer credential")
            self.assertEqual(
                request.url.path, "/v3/rationai/job-1/slides/slide/direct-access"
            )
            return httpx.Response(404)

        gateway = HttpEmpaiaGateway(
            await self.appservice(httpx.MockTransport(handle)), "job-1", "credential"
        )
        try:
            self.assertIsNone(await gateway.direct_access("slide"))
        finally:
            await gateway.close()

    async def test_a_slide_without_a_direct_access_path_is_refused(self) -> None:
        """Verify a 404, a rejection and a malformed answer of the route are final."""
        answers = [
            httpx.Response(404),
            httpx.Response(400),
            httpx.Response(200, json={"storage_path": None}),
            httpx.Response(200, json={"physical_path": 7}),
            httpx.Response(200, json=["slide.tiff"]),
        ]
        for answer in answers:
            with self.subTest(answer=answer.status_code, body=answer.content):
                error = await self.slide_error(
                    httpx.MockTransport(lambda _request, answer=answer: answer)
                )

                self.assertFalse(error.retryable)

    async def test_configuration_rejects_nested_nonfinite_values(self) -> None:
        """Verify configuration rejects nested nonfinite values."""
        gateway = HttpEmpaiaGateway(
            await self.appservice(
                httpx.MockTransport(
                    lambda _request: httpx.Response(
                        200,
                        content='{"global": {"nested": [NaN]}, "customer": {}}',
                    )
                )
            ),
            "job-1",
            "credential",
        )
        try:
            with self.assertRaises(EmpaiaGatewayError):
                await gateway.get_configuration()
        finally:
            await gateway.close()

    async def test_mode_reply_needs_a_known_mode(self) -> None:
        """Verify a mode reply without a known mode is a nonretryable gateway error."""
        replies = iter([{"mode": "PREPROCESSING"}, {}, {"mode": "UNKNOWN"}])
        gateway = HttpEmpaiaGateway(
            await self.appservice(
                httpx.MockTransport(
                    lambda _request: httpx.Response(200, json=next(replies))
                )
            ),
            "job-1",
            "credential",
        )
        try:
            self.assertEqual(await gateway.get_mode(), JobMode.PREPROCESSING)
            for _ in range(2):
                with self.assertRaises(EmpaiaGatewayError) as raised:
                    await gateway.get_mode()
                self.assertFalse(raised.exception.retryable)
        finally:
            await gateway.close()

    async def test_mutation_guard_runs_first_and_a_refusal_sends_nothing(self) -> None:
        """Verify the mutation guard runs before the request and a refusing one sends none."""
        events: list[str] = []
        refusal: Exception | None = None

        async def guard() -> None:
            """Record that mutation guarding ran, refusing once `refusal` is set."""
            events.append("guard")
            if refusal is not None:
                raise refusal

        def handle(request: httpx.Request) -> httpx.Response:
            """Return scenario-specific mock HTTP responses and record or assert requests for this gateway test."""
            self.assertEqual(request.headers["Authorization"], "Bearer credential")
            events.append("request")
            return httpx.Response(503)

        gateway = HttpEmpaiaGateway(
            await self.appservice(httpx.MockTransport(handle)),
            "job-1",
            "credential",
        )
        gateway.set_before_mutation(guard)
        try:
            with self.assertRaises(EmpaiaGatewayError) as raised:
                await gateway.finalize()
            self.assertEqual(events, ["guard", "request"])
            self.assertTrue(raised.exception.retryable)
            self.assertTrue(raised.exception.outcome_unknown)
            refusal = RuntimeError("claim lost")
            with self.assertRaises(RuntimeError) as refused:
                await gateway.finalize()
            self.assertIs(refused.exception, refusal)
            self.assertEqual(events, ["guard", "request", "guard"])
        finally:
            await gateway.close()

    async def test_configuration_is_flattened_and_direct_input_is_linked(self) -> None:
        """Verify configuration is flattened and direct input is linked."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "slide.tiff"
            source.write_bytes(b"slide")

            def handle(request: httpx.Request) -> httpx.Response:
                """Return scenario-specific mock HTTP responses and record or assert requests for this gateway test."""
                if request.url.path.endswith("/configuration"):
                    return httpx.Response(
                        200,
                        json={"global": {"stride": 0.5}, "customer": {"tiles": 8}},
                    )
                if request.url.path.endswith("/direct-access"):
                    return httpx.Response(
                        200,
                        # As CDS answers: absolute under its data directory,
                        # and relative to it.
                        json={
                            "slide_id": "slide-1",
                            "physical_path": str(source),
                            "storage_path": "slide.tiff",
                            "direct_access_supported": True,
                        },
                    )
                raise AssertionError(request.url.path)

            gateway = HttpEmpaiaGateway(
                await self.appservice(httpx.MockTransport(handle)),
                "job-1",
                "credential",
            )
            workspace = Path(directory) / "workspace"
            workspace.mkdir()

            configuration = await gateway.get_configuration()
            destination = await Wsi(Wsi.Options()).materialize(
                gateway, EmpaiaInput("slide"), workspace
            )

            self.assertEqual(configuration, {"stride": 0.5, "tiles": 8})
            self.assertEqual(destination, workspace / source.name)
            self.assertTrue(destination.is_symlink())
            self.assertEqual(destination.read_bytes(), b"slide")
            await gateway.close()

    async def test_inline_outputs_and_lifecycle_use_appservice_contract(self) -> None:
        """Verify inline outputs and lifecycle use AppService contract."""
        requests: list[tuple[str, str, object | None]] = []

        def handle(request: httpx.Request) -> httpx.Response:
            """Return scenario-specific mock HTTP responses and record or assert requests for this gateway test."""
            body = json.loads(request.content) if request.content else None
            requests.append((request.method, request.url.path, body))
            if request.method == "POST":
                assert body is not None
                return httpx.Response(200, json={**body, "id": PIXELMAP_ID})
            return httpx.Response(200, json={})

        gateway = HttpEmpaiaGateway(
            await self.appservice(httpx.MockTransport(handle)),
            "job-1",
            "credential",
        )

        await gateway.post_output(
            "score", primitive_body("score", "job-1", PrimitiveType.FLOAT, 0.75)
        )
        await gateway.finalize()
        await gateway.report_failure("failed safely")
        await gateway.close()

        method, path, body = requests[0]
        assert isinstance(body, dict)
        self.assertEqual((method, path), ("POST", "/v3/job-1/outputs/score"))
        # The SDK sends the whole typed model; these are the fields that matter.
        self.assertEqual(
            {
                key: body[key]
                for key in ("name", "type", "value", "creator_id", "creator_type")
            },
            {
                "name": "score",
                "type": "float",
                "value": 0.75,
                "creator_id": "job-1",
                "creator_type": "job",
            },
        )
        self.assertEqual(
            requests[1:],
            [
                ("PUT", "/v3/job-1/finalize", None),
                ("PUT", "/v3/job-1/failure", {"user_message": "failed safely"}),
            ],
        )

    async def test_input_presence_comes_from_appservice_404(self) -> None:
        """Verify a 404 means the job lacks the input, while other failures stay errors."""

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/inputs/slide"):
                return httpx.Response(200, json={"id": "slide-1"})
            if request.url.path.endswith("/inputs/region_of_interest"):
                return httpx.Response(404, json={"detail": "No such input"})
            return httpx.Response(503)

        gateway = HttpEmpaiaGateway(
            await self.appservice(httpx.MockTransport(handle)),
            "job-1",
            "credential",
        )
        try:
            self.assertTrue(await gateway.has_input("slide"))
            self.assertFalse(await gateway.has_input("region_of_interest"))
            with self.assertRaises(EmpaiaGatewayError) as raised:
                await gateway.has_input("other")
            self.assertTrue(raised.exception.retryable)
        finally:
            await gateway.close()

    async def test_a_rectangle_becomes_a_region_and_a_slide_needs_the_slide_volume(
        self,
    ) -> None:
        """A rectangle is a region in level-0 pixels; a slide is never downloaded."""

        def handle(request: httpx.Request) -> httpx.Response:
            """Return scenario-specific mock HTTP responses and record or assert requests for this gateway test."""
            if request.url.path.endswith("/direct-access"):
                return httpx.Response(404)
            if request.url.path.endswith("/inputs/slide"):
                return httpx.Response(
                    200,
                    json=slide_data(1200, 600),
                )
            if request.url.path.endswith("/inputs/region_of_interest"):
                return httpx.Response(
                    200,
                    json={"upper_left": [10.2, 20.8], "width": 100, "height": 50},
                )
            raise AssertionError(request.url.path)

        with TemporaryDirectory() as directory:
            gateway = HttpEmpaiaGateway(
                await self.appservice(httpx.MockTransport(handle)),
                "job-1",
                "credential",
            )

            destination = await RECTANGLE.materialize(
                gateway, EmpaiaInput("region_of_interest", "slide"), Path(directory)
            )

            (region,) = regions.read(destination)
            self.assertEqual(destination, Path(directory) / "regions.geojson")
            # Without an annotation ID, the region is named after the input.
            self.assertEqual(region.id, "region_of_interest")
            self.assertEqual(region.geometry.bounds, (10.2, 20.8, 110.2, 70.8))

            # A slide must be on the slide volume; there is no download.
            with self.assertRaises(EmpaiaGatewayError) as raised:
                await Wsi(Wsi.Options()).materialize(
                    gateway, EmpaiaInput("slide"), Path(directory) / "slide"
                )
            self.assertFalse(raised.exception.retryable)
            await gateway.close()

    async def test_the_score_grid_publisher_uploads_through_the_sdk(
        self,
    ) -> None:
        uploaded: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/inputs/slide"):
                return httpx.Response(200, json=SLIDE)
            if request.method == "POST":
                body = json.loads(request.content)
                self.assertEqual(
                    [level["slide_level"] for level in body["levels"]], [4, 5]
                )
                return httpx.Response(200, json=created(body))
            if request.method == "PUT" and "/pixelmaps/" in request.url.path:
                uploaded.append(request.url.path)
                return httpx.Response(204)
            raise AssertionError((request.method, request.url.path))

        values = np.zeros((1, 4, 6), dtype=np.float32)
        scored = np.zeros((4, 6), dtype=bool)
        values[0, 1, 2], scored[1, 2] = 0.75, True
        with TemporaryDirectory() as directory:
            path = Path(directory) / "heatmap.npz"
            write_score_grid(
                path,
                ScoreGrid(values, scored, 0, (384, 256), 64.0, (0.25, 0.25)),
            )
            gateway = HttpEmpaiaGateway(
                await self.appservice(httpx.MockTransport(handle)),
                "job-1",
                "credential",
            )
            commit = await ContinuousPixelmap.from_options(
                {"type": "continuous_pixelmap"}
            ).prepare(
                gateway, EmpaiaOutput("heatmap", "slide"), path, FORMAT.media_type
            )  # type: ignore[attr-defined]
            await commit()
            await gateway.close()

        # One tile on each of levels 4 and 5.
        self.assertEqual(len(uploaded), 2)

    async def test_configuration_rejects_ambiguous_sections(self) -> None:
        """Verify configuration rejects ambiguous sections."""
        gateway = HttpEmpaiaGateway(
            await self.appservice(
                httpx.MockTransport(
                    lambda _request: httpx.Response(
                        200,
                        json={"global": {"tiles": 8}, "customer": {"tiles": 16}},
                    )
                )
            ),
            "job-1",
            "credential",
        )

        with self.assertRaises(EmpaiaGatewayError) as raised:
            await gateway.get_configuration()

        self.assertFalse(raised.exception.retryable)
        await gateway.close()


if __name__ == "__main__":
    unittest.main()
