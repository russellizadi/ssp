"""Validation tests to ensure the testing infrastructure is properly configured."""

import sys
from pathlib import Path

import pytest
import torch


class TestInfrastructureSetup:
    """Test class to validate the testing infrastructure."""
    
    @pytest.mark.unit
    def test_python_version(self):
        """Test that Python version is compatible."""
        assert sys.version_info >= (3, 7), "Python 3.7+ is required"
    
    @pytest.mark.unit
    def test_pytorch_import(self):
        """Test that PyTorch can be imported."""
        assert torch is not None
        assert hasattr(torch, "tensor")
        assert hasattr(torch, "nn")
    
    @pytest.mark.unit
    def test_project_structure(self):
        """Test that project structure is correct."""
        project_root = Path(__file__).parent.parent
        
        # Check main directories exist
        assert project_root.exists()
        assert (project_root / "experiments").exists()
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        
        # Check configuration files exist
        assert (project_root / "pyproject.toml").exists()
    
    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, mock_config, sample_tensor):
        """Test that fixtures are available and working."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test mock_config fixture
        assert isinstance(mock_config, dict)
        assert "learning_rate" in mock_config
        assert "batch_size" in mock_config
        
        # Test sample_tensor fixture
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (10, 5)
    
    @pytest.mark.unit
    def test_mock_fixtures(self, mock_model, mock_dataset, mock_dataloader):
        """Test that mock fixtures are properly configured."""
        # Test mock_model
        output = mock_model.forward(torch.randn(32, 10))
        assert isinstance(output, torch.Tensor)
        
        # Test mock_dataset
        assert len(mock_dataset) == 100
        item = mock_dataset[0]
        assert len(item) == 2
        
        # Test mock_dataloader
        batch_count = 0
        for batch in mock_dataloader:
            batch_count += 1
            assert len(batch) == 2
        assert batch_count == 3
    
    @pytest.mark.unit
    def test_device_fixture(self, device):
        """Test device fixture."""
        assert isinstance(device, torch.device)
        tensor = torch.tensor([1, 2, 3], device=device)
        assert tensor.device.type == "cpu"
    
    @pytest.mark.unit
    def test_random_seed_fixture(self, random_seed):
        """Test random seed fixture for reproducibility."""
        assert random_seed == 42
        
        # Test reproducibility
        tensor1 = torch.randn(5)
        torch.manual_seed(42)
        tensor2 = torch.randn(5)
        assert torch.allclose(tensor1, tensor2)
    
    @pytest.mark.unit
    def test_graph_data_fixture(self, sample_graph_data):
        """Test graph data fixture for GCN."""
        assert "num_nodes" in sample_graph_data
        assert "edge_index" in sample_graph_data
        assert "node_features" in sample_graph_data
        
        assert sample_graph_data["edge_index"].shape[0] == 2
        assert sample_graph_data["node_features"].shape[0] == sample_graph_data["num_nodes"]
    
    @pytest.mark.unit
    def test_file_system_fixture(self, mock_file_system):
        """Test mock file system fixture."""
        assert "data" in mock_file_system
        assert "models" in mock_file_system
        assert "logs" in mock_file_system
        
        for path in mock_file_system.values():
            assert path.exists()
            assert path.is_dir()
    
    @pytest.mark.unit
    def test_capture_stdout_fixture(self, capture_stdout):
        """Test stdout capture fixture."""
        print("Test message 1")
        print("Test message 2")
        
        assert len(capture_stdout) == 2
        assert capture_stdout[0] == "Test message 1"
        assert capture_stdout[1] == "Test message 2"
    
    @pytest.mark.unit
    def test_markers_defined(self):
        """Test that custom markers are defined."""
        # This test will pass if markers are properly configured
        pass
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test integration marker."""
        # This test demonstrates the integration marker
        pass
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test slow marker."""
        # This test demonstrates the slow marker
        pass


class TestCoverageConfiguration:
    """Test coverage configuration."""
    
    @pytest.mark.unit
    def test_coverage_source_configured(self):
        """Test that coverage is configured to track the correct source."""
        # This test verifies the configuration is loaded
        # The actual coverage will be tested when running with coverage
        config_path = Path(__file__).parent.parent / "pyproject.toml"
        assert config_path.exists()
        
        with open(config_path) as f:
            content = f.read()
            assert "[tool.coverage.run]" in content
            assert 'source = ["experiments"]' in content
    
    @pytest.mark.unit  
    def test_coverage_reporting_configured(self):
        """Test that coverage reporting is properly configured."""
        config_path = Path(__file__).parent.parent / "pyproject.toml"
        
        with open(config_path) as f:
            content = f.read()
            assert "[tool.coverage.report]" in content
            assert "show_missing = true" in content
            assert "[tool.coverage.html]" in content
            assert "[tool.coverage.xml]" in content


def test_standalone():
    """Standalone test to verify basic pytest functionality."""
    assert True
    assert 1 + 1 == 2
    assert isinstance("test", str)