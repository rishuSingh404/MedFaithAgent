"""
MedXAI Tracing Utilities

Execution tracing with timestamps for debugging and reproducibility.
"""

import time
import functools
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass, field

from schemas import TraceEntry


@dataclass
class Tracer:
    """
    Execution tracer for MedXAI pipeline.
    
    Records tool calls with timestamps and results for the final JSON trace.
    """
    
    entries: List[TraceEntry] = field(default_factory=list)
    rng_seed: Optional[int] = None
    start_time: Optional[datetime] = None
    
    def start(self, seed: int) -> None:
        """
        Start tracing session.
        
        Args:
            seed: RNG seed used for this session
        """
        self.entries = []
        self.rng_seed = seed
        self.start_time = datetime.now(timezone.utc)
    
    def _get_timestamp(self) -> str:
        """Get current ISO timestamp."""
        return datetime.now(timezone.utc).isoformat()
    
    def add(self, tool: str, key: str, value: Any) -> None:
        """
        Add a trace entry.
        
        Args:
            tool: Tool name that was invoked
            key: Result key identifier
            value: Result value (summary, not full data)
        """
        # Summarize large values
        summarized_value = self._summarize_value(value)
        
        entry = TraceEntry(
            time=self._get_timestamp(),
            tool=tool,
            key=key,
            value=summarized_value
        )
        self.entries.append(entry)
    
    def _summarize_value(self, value: Any, max_length: int = 100) -> Any:
        """
        Summarize a value for trace logging.
        
        Args:
            value: Value to summarize
            max_length: Maximum string length
            
        Returns:
            Summarized value
        """
        if isinstance(value, str):
            if len(value) > max_length:
                if value.startswith("data:") or len(value) > 1000:
                    # Likely base64 data
                    return f"<base64:{len(value)} chars>"
                return value[:max_length] + "..."
            return value
        elif isinstance(value, list):
            if len(value) > 10:
                return f"[{len(value)} items]"
            return value
        elif isinstance(value, dict):
            # Summarize large dicts
            summarized = {}
            for k, v in value.items():
                summarized[k] = self._summarize_value(v)
            return summarized
        elif isinstance(value, float):
            return round(value, 4)
        return value
    
    def get_trace(self) -> List[Dict]:
        """
        Get trace entries as list of dicts.
        
        Returns:
            List of trace entry dicts
        """
        return [entry.model_dump() for entry in self.entries]
    
    def get_duration(self) -> Optional[float]:
        """
        Get total duration in seconds.
        
        Returns:
            Duration in seconds or None if not started
        """
        if self.start_time is None:
            return None
        return (datetime.now(timezone.utc) - self.start_time).total_seconds()
    
    def log_tool_call(
        self,
        tool: str,
        args: Dict,
        result: Any,
        result_key: str = "result"
    ) -> None:
        """
        Log a complete tool call with args and result.
        
        Args:
            tool: Tool name
            args: Tool arguments
            result: Tool result
            result_key: Key to use for result in trace
        """
        # Log the call
        self.add(tool, "call", self._summarize_value(args))
        
        # Log the result
        if isinstance(result, dict):
            for key, value in result.items():
                self.add(tool, key, value)
        else:
            self.add(tool, result_key, result)


# Global tracer instance
_global_tracer: Optional[Tracer] = None


def get_tracer() -> Tracer:
    """Get or create global tracer instance."""
    global _global_tracer
    if _global_tracer is None:
        _global_tracer = Tracer()
    return _global_tracer


def reset_tracer(seed: int) -> Tracer:
    """
    Reset global tracer with new seed.
    
    Args:
        seed: RNG seed for this session
        
    Returns:
        Reset tracer instance
    """
    global _global_tracer
    _global_tracer = Tracer()
    _global_tracer.start(seed)
    return _global_tracer


def trace_call(tool_name: str, result_key: str = "result"):
    """
    Decorator for tracing tool calls.
    
    Args:
        tool_name: Name identifier for this tool
        result_key: Key to use for result in trace
        
    Example:
        @trace_call("qwen_score", result_key="P0")
        def qwen_score(image_url: str, question: str) -> dict:
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            tracer = get_tracer()
            
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            
            # Build args dict for logging
            call_args = {}
            if args:
                # Try to get parameter names from function
                import inspect
                sig = inspect.signature(func)
                params = list(sig.parameters.keys())
                for i, arg in enumerate(args):
                    if i < len(params):
                        call_args[params[i]] = arg
                    else:
                        call_args[f"arg{i}"] = arg
            call_args.update(kwargs)
            call_args["_elapsed_ms"] = round(elapsed * 1000, 2)
            
            # Log to tracer
            tracer.log_tool_call(tool_name, call_args, result, result_key)
            
            return result
        
        return wrapper
    return decorator


def mask_api_key(key: str) -> str:
    """
    Mask an API key for safe logging.
    
    Args:
        key: API key string
        
    Returns:
        Masked key (first 4 + last 4 chars)
    """
    if not key or len(key) < 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"

