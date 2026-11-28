"""How a run keeps keys in flight: the concurrency limits and the delivery loop.

Both runners process a list of keys the same way: at most `in_flight` keys at
once, each finished key handed to `deliver` as it finishes, or in key order
when the receiver needs that. The loop lives here once; what a key is and
where its result goes belongs to the caller.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable


@dataclass(frozen=True)
class Concurrency:
    """How much of one run happens at once; the defaults are the replica settings'.

    Attributes:
        read_threads: Threads for source loads and component steps.
        in_flight: Keys being processed at once, at least; a run raises it
            to its largest model batch.
    """

    read_threads: int = 2
    in_flight: int = 4

    def __post_init__(self) -> None:
        """Refuse limits below one.

        Raises:
            ValueError: If a limit is below one.
        """
        if self.read_threads < 1 or self.in_flight < 1:
            raise ValueError("read_threads and in_flight must be at least 1")


async def stream_keys[K, R](
    keys: Iterable[K],
    process: Callable[[K], Awaitable[R]],
    deliver: Callable[[R], None],
    *,
    in_flight: int,
    ordered: bool,
) -> None:
    """Process every key with at most `in_flight` keys at once.

    Results reach `deliver` as each task finishes, or in key order when
    `ordered`. A failure or a cancellation cancels the keys still running and
    waits for them before it propagates.

    Args:
        keys: The keys, in run order.
        process: Turns one key into its result.
        deliver: Takes one finished key's result; it runs on the event loop.
        in_flight: Keys processed at once.
        ordered: Whether results must reach `deliver` in key order.
    """
    pending: deque[asyncio.Task[R]] = deque()

    async def finish(key: K) -> R:
        """Process one key; deliver at once unless the order matters.

        Args:
            key: The key.

        Returns:
            Its result.
        """
        result = await process(key)
        if not ordered:
            deliver(result)
        return result

    async def settle_one() -> None:
        """Wait for one task: the oldest when ordered, else any."""
        if ordered:
            # The head stays registered until it is done, so cancelling
            # the run reaches it.
            result = await pending[0]
            pending.popleft()
            deliver(result)
            return
        finished, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in finished:
            pending.remove(task)
            task.result()

    try:
        for key in keys:
            if len(pending) >= in_flight:
                await settle_one()
            pending.append(asyncio.create_task(finish(key)))
        while pending:
            await settle_one()
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
