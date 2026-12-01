"""The RationAI direct-access route of the App Service, requested by model-service.

The SDK's private `_fetch_direct_access_info` answers None for a failed
request as for a 404, which would fail a job for good over an outage. This
route makes the request on model-service's own session, so a failure is
raised for the gateway to classify, and only a 404 means the input has no
path.
"""

from __future__ import annotations

from aiohttp import ClientSession, ClientTimeout

from model_service.providers.empaia.app_service.responses import DirectAccessResponse


class DirectAccessRoute:
    """GETs one job's direct-access answers with the job's credential."""

    def __init__(
        self, api_url: str, job_id: str, credential: str, timeout: float | None
    ) -> None:
        """Keep the connection settings; the session opens on the first request.

        Args:
            api_url: The App Service URL of the job.
            job_id: The EMPAIA job ID.
            credential: The job's token.
            timeout: Total seconds per request; None keeps aiohttp's default.
        """
        self._api_url = api_url
        self._job_id = job_id
        self._credential = credential
        self._timeout = timeout
        self._session: ClientSession | None = None

    async def get(self, name: str) -> DirectAccessResponse | None:
        """GET the route's answer for an input.

        Args:
            name: The EMPAIA input key.

        Returns:
            The answer, or None on a 404: the route has no path for the input.

        Raises:
            ClientError, TimeoutError, ValueError: For the gateway to classify.
            EmpaiaGatewayError: Not retryable if the answer is malformed.
        """
        async with self._open().get(
            f"/v3/rationai/{self._job_id}/slides/{name}/direct-access"
        ) as response:
            if response.status == 404:
                return None
            response.raise_for_status()
            return DirectAccessResponse.parse(await response.json())

    async def close(self) -> None:
        """Close the session if a request opened it."""
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _open(self) -> ClientSession:
        """The session, opened on first use so that it binds the running loop."""
        if self._session is None:
            self._session = ClientSession(
                self._api_url,
                headers={"Authorization": f"Bearer {self._credential}"},
                # aiohttp takes None as its default timeout.
                timeout=None
                if self._timeout is None
                else ClientTimeout(total=self._timeout),
            )
        return self._session
