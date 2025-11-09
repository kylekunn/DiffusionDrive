import pytorch_lightning as pl

from torch import Tensor
from typing import Any, Dict, Optional, Tuple

from navsim.agents.abstract_agent import AbstractAgent


class AgentLightningModule(pl.LightningModule):
    """Pytorch lightning wrapper for learnable agent."""

    def __init__(self, agent: AbstractAgent, swanlab_context: Optional[Dict[str, Any]] = None):
        """
        Initialise the lightning module wrapper.
        :param agent: agent interface in NAVSIM
        """
        super().__init__()
        self.agent = agent
        self._swanlab_context = swanlab_context or {}

    def _step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], logging_prefix: str) -> Tensor:
        """
        Propagates the model forward and backwards and computes/logs losses and metrics.
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param logging_prefix: prefix where to log step
        :return: scalar loss
        """
        features, targets = batch
        prediction = self.agent.forward(features, targets)
        # loss = self.agent.compute_loss(features, targets, prediction)
        # self.log(f"{logging_prefix}/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        # return loss
        loss_dict = self.agent.compute_loss(features, targets, prediction)
        metrics_to_log: Dict[str, Tensor] = {}
        for k, v in loss_dict.items():
            if v is not None:
                self.log(f"{logging_prefix}/{k}", v, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=len(batch[0]))
                metrics_to_log[k] = v
        self._log_to_swanlab(metrics_to_log, logging_prefix)
        return loss_dict['loss']

    def training_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int) -> Tensor:
        """
        Step called on training samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "train")

    def validation_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int):
        """
        Step called on validation samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "val")

    def configure_optimizers(self):
        """Inherited, see superclass."""
        return self.agent.get_optimizers()

    def _log_to_swanlab(self, metrics: Dict[str, Tensor], logging_prefix: str) -> None:
        if not metrics:
            return
        if not self._swanlab_context:
            return
        trainer = getattr(self, "trainer", None)
        if trainer is not None and hasattr(trainer, "is_global_zero") and not trainer.is_global_zero:
            return

        run = self._swanlab_context.get("run")
        module = self._swanlab_context.get("module")
        log_fn = self._swanlab_context.get("log_fn")

        payload: Dict[str, float] = {}
        for key, value in metrics.items():
            if value is None:
                continue
            tensor_value = value
            if hasattr(tensor_value, "detach"):
                tensor_value = tensor_value.detach()
            if hasattr(tensor_value, "item"):
                try:
                    scalar = float(tensor_value.item())
                except (TypeError, ValueError):
                    continue
            elif isinstance(tensor_value, (float, int)):
                scalar = float(tensor_value)
            else:
                continue
            payload[f"{logging_prefix}/{key}"] = scalar

        if not payload:
            return

        payload.setdefault("epoch", float(self.current_epoch))
        step_value = int(getattr(self, "global_step", 0))

        if callable(log_fn):
            log_fn(payload, step=step_value)
            return

        if run is not None:
            log_method = getattr(run, "log", None)
            if callable(log_method):
                log_method(payload, step=step_value)
                return

        if module is not None:
            module_log = getattr(module, "log", None)
            if callable(module_log):
                module_log(payload, step=step_value)
