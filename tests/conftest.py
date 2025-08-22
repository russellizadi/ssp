"""Shared pytest fixtures and configuration."""

import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any, Generator
from unittest.mock import MagicMock

import pytest
import torch

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for testing.
    
    Yields:
        Path: Path to the temporary directory.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Create a mock configuration dictionary.
    
    Returns:
        Dict[str, Any]: Mock configuration with common settings.
    """
    return {
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 10,
        "hidden_dim": 128,
        "dropout": 0.5,
        "device": "cpu",
        "seed": 42,
        "data_dir": "./data",
        "output_dir": "./output",
        "log_interval": 100,
    }


@pytest.fixture
def sample_tensor() -> torch.Tensor:
    """Create a sample tensor for testing.
    
    Returns:
        torch.Tensor: A sample 2D tensor.
    """
    torch.manual_seed(42)
    return torch.randn(10, 5)


@pytest.fixture
def sample_batch() -> Dict[str, torch.Tensor]:
    """Create a sample batch of data.
    
    Returns:
        Dict[str, torch.Tensor]: Sample batch with inputs and labels.
    """
    torch.manual_seed(42)
    return {
        "inputs": torch.randn(32, 10),
        "labels": torch.randint(0, 2, (32,)),
        "mask": torch.ones(32, dtype=torch.bool),
    }


@pytest.fixture
def mock_model() -> MagicMock:
    """Create a mock PyTorch model.
    
    Returns:
        MagicMock: Mock model with forward method.
    """
    model = MagicMock()
    model.forward.return_value = torch.randn(32, 10)
    model.parameters.return_value = [torch.randn(10, 10)]
    model.eval.return_value = model
    model.train.return_value = model
    model.to.return_value = model
    return model


@pytest.fixture
def mock_dataset() -> MagicMock:
    """Create a mock dataset.
    
    Returns:
        MagicMock: Mock dataset with len and getitem methods.
    """
    dataset = MagicMock()
    dataset.__len__.return_value = 100
    dataset.__getitem__.return_value = (torch.randn(10), torch.tensor(1))
    return dataset


@pytest.fixture
def mock_dataloader(mock_dataset) -> MagicMock:
    """Create a mock DataLoader.
    
    Args:
        mock_dataset: Mock dataset fixture.
    
    Returns:
        MagicMock: Mock DataLoader.
    """
    dataloader = MagicMock()
    dataloader.dataset = mock_dataset
    dataloader.__iter__.return_value = iter([
        (torch.randn(32, 10), torch.randint(0, 2, (32,)))
        for _ in range(3)
    ])
    dataloader.__len__.return_value = 3
    return dataloader


@pytest.fixture
def device() -> torch.device:
    """Get the appropriate device for testing.
    
    Returns:
        torch.device: CPU device for consistent testing.
    """
    return torch.device("cpu")


@pytest.fixture
def random_seed() -> int:
    """Set random seeds for reproducibility.
    
    Returns:
        int: The seed value used.
    """
    seed = 42
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


@pytest.fixture(autouse=True)
def reset_torch_state():
    """Reset PyTorch state before each test."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def sample_graph_data() -> Dict[str, Any]:
    """Create sample graph data for GCN testing.
    
    Returns:
        Dict[str, Any]: Graph data with nodes, edges, and features.
    """
    num_nodes = 20
    num_features = 10
    
    return {
        "num_nodes": num_nodes,
        "num_features": num_features,
        "edge_index": torch.randint(0, num_nodes, (2, 50)),
        "node_features": torch.randn(num_nodes, num_features),
        "labels": torch.randint(0, 3, (num_nodes,)),
        "train_mask": torch.zeros(num_nodes, dtype=torch.bool),
        "val_mask": torch.zeros(num_nodes, dtype=torch.bool),
        "test_mask": torch.zeros(num_nodes, dtype=torch.bool),
    }


@pytest.fixture
def capture_stdout(monkeypatch) -> list:
    """Capture stdout output during tests.
    
    Args:
        monkeypatch: Pytest monkeypatch fixture.
    
    Returns:
        list: List that will contain captured output.
    """
    captured = []
    
    def mock_print(*args, **kwargs):
        captured.append(" ".join(str(arg) for arg in args))
    
    monkeypatch.setattr("builtins.print", mock_print)
    return captured


@pytest.fixture
def mock_file_system(tmp_path) -> Dict[str, Path]:
    """Create a mock file system structure.
    
    Args:
        tmp_path: Pytest tmp_path fixture.
    
    Returns:
        Dict[str, Path]: Dictionary of created paths.
    """
    paths = {
        "data": tmp_path / "data",
        "models": tmp_path / "models",
        "logs": tmp_path / "logs",
        "checkpoints": tmp_path / "checkpoints",
    }
    
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    
    return paths


# Markers for test organization
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "unit: Unit tests for individual components"
    )
    config.addinivalue_line(
        "markers", "integration: Integration tests for component interactions"
    )
    config.addinivalue_line(
        "markers", "slow: Tests that take a long time to run"
    )
    config.addinivalue_line(
        "markers", "gpu: Tests that require GPU"
    )
    config.addinivalue_line(
        "markers", "network: Tests that require network access"
    )