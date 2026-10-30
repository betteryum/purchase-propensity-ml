from pathlib import Path

from purchase_propensity.features.contract import load_feature_contract


CONTRACT_PATH = Path("configs/feature_contract.yaml")


def test_contract_is_internally_valid() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    contract.validate()


def test_model_has_expected_feature_count() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    assert len(contract.numeric_features) == 19
    assert len(contract.categorical_features) == 6
    assert len(contract.model_features) == 25


def test_download_interface_has_expected_column_count() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    assert len(contract.download_columns) == 29
    assert len(set(contract.download_columns)) == 29


def test_contract_accounts_for_all_source_columns() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    assert len(contract.source_columns) == 37
    assert len(set(contract.source_columns)) == 37


def test_future_audit_columns_are_not_downloaded() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    assert set(contract.audit_columns).isdisjoint(contract.download_columns)


def test_identifiers_and_target_are_not_features() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    prohibited = {
        *contract.identifier_columns,
        contract.target,
        contract.split_column,
    }
    assert prohibited.isdisjoint(contract.model_features)


def test_test_and_purged_splits_are_locked() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    assert set(contract.allowed_download_splits) == {"train", "validation"}
    assert set(contract.locked_splits) == {"test", "purged"}

