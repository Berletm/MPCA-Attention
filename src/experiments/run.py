from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if __package__ in (None, ''):
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


@hydra.main(
    config_path=str(PROJECT_ROOT / "configs"),
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    from src.experiments.tracking import tracked_run
    from src.experiments.nested import run_nested, run_prepare
    from src.experiments.smoke import run_smoke
    from src.experiments.holdout import run_holdout
    from src.experiments.memorize import run_memorize
    from src.experiments.fold_check import run_fold_check
    from src.experiments.diagnostics import run_diagnostics

    with tracked_run(cfg, project=PROJECT_ROOT):
        runners = {
            'nested': run_nested,
            'holdout': run_holdout,
            'memorize': run_memorize,
            'fold_check': run_fold_check,
            'diagnostics': run_diagnostics,
            'smoke': run_smoke,
            'prepare': run_prepare,
        }
        runner = runners[cfg.mode]
        runner(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == '__main__':
    main()
