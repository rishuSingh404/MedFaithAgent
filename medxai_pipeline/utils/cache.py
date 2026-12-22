"""
MedXAI Caching Utilities

Disk-based caching for expensive operations (API calls, model inference).
"""

import hashlib
import json
import functools
from typing import Any, Callable, Optional
from pathlib import Path

import diskcache

from config import CACHE_DIR


class CacheManager:
    """
    Manages disk-based caching for MedXAI operations.
    
    Caches are keyed by (operation, input_hash) pairs.
    """
    
    def __init__(self, cache_dir: Optional[Path] = None, size_limit: int = 10 * 1024**3):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Directory for cache storage
            size_limit: Maximum cache size in bytes (default 10GB)
        """
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache = diskcache.Cache(
            str(self.cache_dir),
            size_limit=size_limit,
            eviction_policy="least-recently-used"
        )
    
    def _compute_key(self, operation: str, *args, **kwargs) -> str:
        """
        Compute a cache key from operation name and arguments.
        
        Args:
            operation: Name of the operation
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Hash string key
        """
        # Serialize arguments
        key_parts = [operation]
        
        for arg in args:
            if isinstance(arg, (str, int, float, bool)):
                key_parts.append(str(arg))
            elif isinstance(arg, (list, dict)):
                key_parts.append(json.dumps(arg, sort_keys=True))
            else:
                key_parts.append(str(hash(str(arg))))
        
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"{k}={v}")
        
        # Create hash
        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()[:32]
    
    def get(self, operation: str, *args, **kwargs) -> Optional[Any]:
        """
        Get cached result if available.
        
        Args:
            operation: Operation name
            *args: Original call arguments
            **kwargs: Original call keyword arguments
            
        Returns:
            Cached result or None
        """
        key = self._compute_key(operation, *args, **kwargs)
        return self.cache.get(key)
    
    def set(self, operation: str, result: Any, *args, **kwargs) -> None:
        """
        Cache a result.
        
        Args:
            operation: Operation name
            result: Result to cache
            *args: Original call arguments
            **kwargs: Original call keyword arguments
        """
        key = self._compute_key(operation, *args, **kwargs)
        self.cache.set(key, result)
    
    def delete(self, operation: str, *args, **kwargs) -> bool:
        """
        Delete a cached result.
        
        Args:
            operation: Operation name
            *args: Original call arguments
            **kwargs: Original call keyword arguments
            
        Returns:
            True if deleted, False if not found
        """
        key = self._compute_key(operation, *args, **kwargs)
        return self.cache.delete(key)
    
    def clear(self) -> None:
        """Clear all cached data."""
        self.cache.clear()
    
    def close(self) -> None:
        """Close the cache connection."""
        self.cache.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Global cache instance
_global_cache: Optional[CacheManager] = None


def get_cache() -> CacheManager:
    """Get or create global cache instance."""
    global _global_cache
    if _global_cache is None:
        _global_cache = CacheManager()
    return _global_cache


def clear_cache() -> None:
    """Clear all cached data."""
    global _global_cache
    if _global_cache is not None:
        _global_cache.clear()


def cached_call(operation: str):
    """
    Decorator for caching function calls.
    
    Args:
        operation: Name identifier for this operation
        
    Example:
        @cached_call("qwen_score")
        def qwen_score(image_url: str, question: str) -> dict:
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            cache = get_cache()
            
            # Try to get cached result
            cached_result = cache.get(operation, *args, **kwargs)
            if cached_result is not None:
                return cached_result
            
            # Call function and cache result
            result = func(*args, **kwargs)
            cache.set(operation, result, *args, **kwargs)
            
            return result
        
        return wrapper
    return decorator


def hash_mask(mask_b64: str) -> str:
    """
    Compute hash of a base64-encoded mask for caching.
    
    Args:
        mask_b64: Base64-encoded mask string
        
    Returns:
        Hash string
    """
    return hashlib.sha256(mask_b64.encode()).hexdigest()[:16]


def hash_image_url(url: str) -> str:
    """
    Compute hash of an image URL for caching.
    
    Args:
        url: Image URL
        
    Returns:
        Hash string
    """
    return hashlib.sha256(url.encode()).hexdigest()[:16]

