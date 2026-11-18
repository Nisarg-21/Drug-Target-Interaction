import torch
import torch.nn as nn
import copy
import os
import hashlib
import numpy as np
import pandas as pd
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix, precision_recall_curve, precision_score, accuracy_score, recall_score, f1_score
from models import binary_cross_entropy, cross_entropy_logits, entropy_logits, RandomLayer
from models import within_protein_ranking_loss
from domain_adaptator import ReverseLayerF

from prettytable import PrettyTable
from tqdm import tqdm


class Trainer(object):
    def __init__(self, model, optim, device, train_dataloader, val_dataloader, test_dataloader, opt_da=None, discriminator=None,
                 experiment=None, alpha=1, rank_dataloader=None, entity_ids=None,
                 struct_coverage=None, report_proteins=None, **config):
        self.model = model
        self.optim = optim
        self.device = device
        self.epochs = config["SOLVER"]["MAX_EPOCH"]
        self.current_epoch = 0
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.is_da = config["DA"]["USE"]
        self.alpha = alpha

        self.n_class = config["DECODER"]["BINARY"]

        if opt_da:
            self.optim_da = opt_da
        if self.is_da:
            self.da_method = config["DA"]["METHOD"]
            self.domain_dmm = discriminator
            self.random_layer = getattr(model, 'random_layer', None)

        self.fused_feature_dim = config["PROTEIN"]["ESM_FEATURE_DIM"]
        self.cdan_h_dim = self.fused_feature_dim * self.n_class


        self.da_init_epoch = config["DA"]["INIT_EPOCH"]
        self.init_lamb_da = config["DA"]["LAMB_DA"]
        self.batch_size = config["SOLVER"]["BATCH_SIZE"]
        self.use_da_entropy = config["DA"]["USE_ENTROPY"]
        self.nb_training = len(self.train_dataloader)
        self.step = 0
        self.experiment = experiment

        # iter1 - FIXED (CO-02): hold a deep-copied state_dict rather than a second live CMA.
        # The old code called type(self.model)(**init_params) on every validation improvement,
        # which re-loaded ESM-2 650M and ChemBERTa from disk and briefly doubled GPU memory.
        # iter1 - FIXED (SW-03): best_thred is the operating threshold chosen on the validation
        # set at the best epoch; the test pass reuses it unchanged instead of fitting its own.
        self.best_model_state = None
        self.best_epoch = None
        self.best_auroc = 0
        self.best_thred = 0.5
        self.last_val_thred = 0.5

        self.train_loss_epoch = []
        self.train_model_loss_epoch = []
        self.train_da_loss_epoch = []
        self.val_loss_epoch, self.val_auroc_epoch = [], []
        self.test_metrics = {}
        self.config = config
        self.output_dir = config["RESULT"]["OUTPUT_DIR"]

        # ablation-rank-loss: loader B + ranking settings. With RANK.USE False main.py passes
        # rank_dataloader=None and none of this is used.
        rank_cfg = config.get("RANK", None)
        self.use_rank = bool(rank_cfg is not None and rank_cfg["USE"])
        self.rank_dataloader = rank_dataloader
        if self.use_rank:
            if self.rank_dataloader is None:
                raise ValueError("RANK.USE is True but no rank_dataloader was passed to Trainer")
            if self.is_da:
                raise ValueError("RANK.USE is not supported together with DA.USE")
            if self.n_class != 1:
                raise ValueError("RANK.USE needs DECODER.BINARY == 1 (single-logit head)")
            self.rank_lambda = float(rank_cfg["LAMBDA"])
            self.rank_loss_type = rank_cfg["LOSS"]
            self.rank_temperature = float(rank_cfg["TEMPERATURE"])
        self.rank_log = {"bce_a": [], "bce_b": [], "rank": [], "proteins": [], "unique_proteins": [],
                         "steps_with_rank": [], "b_passes": []}
        # (drug_ids, prot_ids) maps for the per-pair test CSV; None leaves the id columns blank
        self.entity_ids = entity_ids
        # iter7 S-02: md5(sequence) -> fraction of the retained span with real 3Di, for the
        # structure_coverage column of the per-pair test CSV. Empty dict -> column left blank.
        self.struct_coverage = struct_coverage or {}
        # iter7 S-04: ligand-only arm only. The model is fed one fixed protein, so the
        # sequences the test loader yields are all identical and useless for per-target
        # analysis; this maps test-row index -> the pair's TRUE protein so the per-pair CSV
        # still identifies the target. None on every other arm.
        self.report_proteins = report_proteins

        valid_metric_header = ["# Epoch", "AUROC", "AUPRC", "F1", "Recall", "Precision", "Accuracy", "Val_loss"]
        test_metric_header = ["# Best Epoch", "AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "Accuracy",
                              "Threshold", "Test_loss"]
        if self.use_rank:
            # Train_loss is the loader-A BCE, i.e. the same quantity the baseline reports
            train_metric_header = ["# Epoch", "Train_loss", "BCE_B", "Rank_loss", "Rank_proteins"]
        elif not self.is_da:
            train_metric_header = ["# Epoch", "Train_loss"]
        else:
            train_metric_header = ["# Epoch", "Train_loss", "Model_loss", "DA_Loss", "DA_Lambda"]

        self.val_table = PrettyTable(valid_metric_header)
        self.test_table = PrettyTable(test_metric_header)
        self.train_table = PrettyTable(train_metric_header)

    def da_lambda_decay(self):
        delta_epoch = self.current_epoch - self.da_init_epoch
        non_init_epoch = self.epochs - self.da_init_epoch
        if non_init_epoch <= 0:
             return self.init_lamb_da if self.current_epoch >= self.da_init_epoch else 0.0
        
        p = (self.current_epoch - self.da_init_epoch) / non_init_epoch
        p = max(0.0, min(1.0, p))
        
        grow_fact = 2.0 / (1.0 + np.exp(-10 * p)) - 1
        grow_fact = (grow_fact + 1) / 2.0

        return self.init_lamb_da * grow_fact

    def train(self):
        float2str = lambda x: '%0.4f' % x
        for i in range(self.epochs):
            self.current_epoch += 1
            if self.use_rank:
                train_loss, bce_b, rank_loss, n_proteins = self.train_rank_epoch()
                train_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [train_loss, bce_b, rank_loss])) \
                            + [str(n_proteins)]
                if self.experiment:
                    self.experiment.log_metric("train_epoch model loss", train_loss, epoch=self.current_epoch)
                    self.experiment.log_metric("train_epoch rank loss", rank_loss, epoch=self.current_epoch)
            elif not self.is_da:
                train_loss = self.train_epoch()
                train_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [train_loss]))
                if self.experiment:
                    self.experiment.log_metric("train_epoch model loss", train_loss, epoch=self.current_epoch)
            else:
                train_loss, model_loss, da_loss, epoch_lamb = self.train_da_epoch()
                train_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [train_loss, model_loss,
                                                                                        da_loss, epoch_lamb]))
                self.train_model_loss_epoch.append(model_loss)
                self.train_da_loss_epoch.append(da_loss)
                if self.experiment:
                    self.experiment.log_metric("train_epoch total loss", train_loss, epoch=self.current_epoch)
                    self.experiment.log_metric("train_epoch model loss", model_loss, epoch=self.current_epoch)
                    if self.current_epoch >= self.da_init_epoch:
                         self.experiment.log_metric("train_epoch da loss", da_loss, epoch=self.current_epoch)
                         self.experiment.log_metric("train_epoch da lambda", epoch_lamb, epoch=self.current_epoch)


            self.train_table.add_row(train_lst)
            self.train_loss_epoch.append(train_loss)

            auroc, auprc, val_loss, accuracy, precision, recall, f1 = self.test(dataloader="val")

            if self.experiment:
                self.experiment.log_metric("valid_epoch model loss", val_loss, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch auroc", auroc, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch auprc", auprc, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch accuracy", accuracy, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch precision", precision, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch recall", recall, epoch=self.current_epoch)
                self.experiment.log_metric("valid_epoch f1", f1, epoch=self.current_epoch)


            val_lst = ["epoch " + str(self.current_epoch)] + list(map(float2str, [auroc, auprc, f1, recall, precision, accuracy, val_loss]))
            self.val_table.add_row(val_lst)
            self.val_loss_epoch.append(val_loss)
            self.val_auroc_epoch.append(auroc)

            # iter1 - FIXED (CO-02, SW-03): snapshot the weights by deepcopy, and freeze this
            # epoch's validation threshold alongside them so test never picks its own.
            if auroc >= self.best_auroc:
                self.best_model_state = copy.deepcopy(self.model.state_dict())

                self.best_auroc = auroc
                self.best_epoch = self.current_epoch
                self.best_thred = self.last_val_thred
                print(f"New best model found at epoch {self.best_epoch} with AUROC: {self.best_auroc:.4f}")

                # iter2 - crash-safety: until now the only write to disk was save_result() after
                # the final epoch, so a crash (OOM, preemption, node death) mid-run threw away
                # every best model the run had found. Persist each new best immediately; the
                # end-of-run save_result() below is unchanged and still writes its own files.
                #
                # Written via a temp file + os.replace() rather than straight to best_model.pth:
                # a crash *during* that write would leave a truncated, unloadable
                # best_model.pth - and would already have destroyed the previous good one.
                # os.replace() is atomic on POSIX, so the file on disk is always either the
                # previous best or the new one, never a half-written mix.
                # iter7 S-03: only the trainable parameters are written (see _trainable_state),
                # which drops the frozen ESM-2/ChemBERTa copies and with them most of the ~2.8 GB.
                os.makedirs(self.output_dir, exist_ok=True)
                best_ckpt_path = os.path.join(self.output_dir, "best_model.pth")
                n_frozen = self._save_trainable(self.best_model_state, best_ckpt_path, atomic=True)
                if self.best_epoch == self.current_epoch and self.current_epoch <= 1:
                    print(f"Checkpoint holds trainable parameters only "
                          f"({n_frozen} frozen encoder tensors excluded)")


            print('Validation at Epoch ' + str(self.current_epoch) + ' with validation loss ' + str(val_loss),
                  " AUROC " + str(auroc) + " AUPRC " + str(auprc) +
                  " F1 " + str(f1) + " Recall " + str(recall) + " Precision " + str(precision) +
                  " Accuracy " + str(accuracy))

        auroc, auprc, f1, sensitivity, specificity, accuracy, test_loss, thred_optim, precision = self.test(dataloader="test")

        test_lst = ["epoch " + str(self.best_epoch)] + list(map(float2str, [auroc, auprc, f1, sensitivity, specificity,
                                                                            accuracy, thred_optim, test_loss]))
        self.test_table.add_row(test_lst)
        print('Test at Best Model of Epoch ' + str(self.best_epoch) + ' with test loss ' + str(test_loss), " AUROC "
              + str(auroc) + " AUPRC " + str(auprc) + " Sensitivity " + str(sensitivity) + " Specificity " +
              str(specificity) + " Accuracy " + str(accuracy) + " Thred_optim " + str(thred_optim) + " F1 " + str(f1) + " Precision " + str(precision))

        self.test_metrics["auroc"] = auroc
        self.test_metrics["auprc"] = auprc
        self.test_metrics["test_loss"] = test_loss
        self.test_metrics["sensitivity"] = sensitivity
        self.test_metrics["specificity"] = specificity
        self.test_metrics["accuracy"] = accuracy
        self.test_metrics["thred_optim"] = thred_optim
        self.test_metrics["best_epoch"] = self.best_epoch
        self.test_metrics["F1"] = f1
        self.test_metrics["Precision"] = precision

        self.save_result()

        if self.experiment:
            self.experiment.log_metric("valid_best_auroc", self.best_auroc)
            self.experiment.log_metric("valid_best_epoch", self.best_epoch)
            self.experiment.log_metric("test_auroc", self.test_metrics["auroc"])
            self.experiment.log_metric("test_auprc", self.test_metrics["auprc"])
            self.experiment.log_metric("test_sensitivity", self.test_metrics["sensitivity"])
            self.experiment.log_metric("test_specificity", self.test_metrics["specificity"])
            self.experiment.log_metric("test_accuracy", self.test_metrics["accuracy"])
            self.experiment.log_metric("test_threshold", self.test_metrics["thred_optim"])
            self.experiment.log_metric("test_f1", self.test_metrics["F1"])
            self.experiment.log_metric("test_precision", self.test_metrics["Precision"])

        return self.test_metrics


    def test(self, dataloader="test"):
        test_loss = 0
        y_label, y_pred = [], []
        pair_smiles, pair_proteins, pair_bce = [], [], []   # ablation-rank-loss: test CSV only

        # iter1 - FIXED (CO-02): the best-epoch weights are loaded into the live model for the
        # test pass and put back afterwards, instead of keeping a second full CMA resident.
        live_state = None
        if dataloader == "test":
            data_loader = self.test_dataloader
            model_to_eval = self.model
            if self.best_model_state is None:
                 print("Warning: No model available for testing.")
                 return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            live_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self.best_model_state)
        elif dataloader == "val":
            data_loader = self.val_dataloader
            model_to_eval = self.model
        else:
            raise ValueError(f"Error key value {dataloader}. Must be 'val' or 'test'.")

        model_to_eval.eval()
        with torch.no_grad():
            num_batches = len(data_loader)
            if num_batches == 0:
                 print(f"Warning: {dataloader} dataloader is empty.")
                 self._restore_live_weights(live_state)   # iter1 - FIXED (CO-02)
                 if dataloader == "test":
                      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.best_thred, 0.0
                 else:
                      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


            for i, (v_d, smiles_sequences, v_p_strings, labels) in enumerate(data_loader):
                v_d = v_d.to(self.device)
                labels = labels.float().to(self.device)

                score, attention_weights = model_to_eval(v_d, smiles_sequences, v_p_strings, mode="eval")

                if self.n_class == 1:
                    n, loss = binary_cross_entropy(score, labels)
                else:
                    n, loss = cross_entropy_logits(score, labels)

                test_loss += loss.item()
                y_label.extend(labels.to("cpu").tolist())
                y_pred.extend(n.to("cpu").tolist())
                if dataloader == "test" and self.n_class == 1:
                    # ablation-rank-loss: per-pair record for the predictions CSV; reads the
                    # same n / labels as above and feeds nothing back into the metrics
                    pair_smiles.extend(smiles_sequences)
                    pair_proteins.extend(v_p_strings)
                    pair_bce.extend(F.binary_cross_entropy(n, labels, reduction="none").to("cpu").tolist())

        # iter1 - FIXED (CO-02): restore the live (current-epoch) weights after a test pass
        self._restore_live_weights(live_state)

        eval_loss = test_loss / num_batches
        if len(y_label) == 0:
             print(f"Warning: No samples processed in {dataloader} evaluation.")
             if dataloader == "test":
                  return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eval_loss, self.best_thred, 0.0
             else:
                  return 0.0, 0.0, eval_loss, 0.0, 0.0, 0.0, 0.0


        auroc = roc_auc_score(y_label, y_pred)
        auprc = average_precision_score(y_label, y_pred)

        y_pred_binary_05 = [1 if prob >= 0.5 else 0 for prob in y_pred]
        accuracy_05 = accuracy_score(y_label, y_pred_binary_05)
        precision_05 = precision_score(y_label, y_pred_binary_05, zero_division=0)
        recall_05 = recall_score(y_label, y_pred_binary_05, zero_division=0)
        f1_05 = f1_score(y_label, y_pred_binary_05, zero_division=0)


        if dataloader == "test":
            # iter1 - FIXED (SW-03): the threshold is no longer searched on the test set. It is
            # self.best_thred, selected on validation at the best epoch, applied here unchanged.
            # F1 is therefore measured at that fixed threshold rather than read off the test ROC.
            # iter1 - FIXED (SW-01): sensitivity and specificity were transposed below - the old
            # sensitivity was TN/(TN+FP) and the old specificity was TP/(TP+FN).
            fpr, tpr, thresholds = roc_curve(y_label, y_pred)
            prec_pr_curve, recall_pr_curve, thresholds_pr_curve = precision_recall_curve(y_label, y_pred)

            thred_optim = self.best_thred

            y_pred_optimal_binary = [1 if prob >= thred_optim else 0 for prob in y_pred]
            cm_optimal = confusion_matrix(y_label, y_pred_optimal_binary)
            f1_optimal = f1_score(y_label, y_pred_optimal_binary, zero_division=0)

            accuracy_optimal = (cm_optimal[0, 0] + cm_optimal[1, 1]) / (sum(sum(cm_optimal)) + 1e-6)
            sensitivity_optimal = cm_optimal[1, 1] / (cm_optimal[1, 0] + cm_optimal[1, 1] + 1e-6)
            specificity_optimal = cm_optimal[0, 0] / (cm_optimal[0, 0] + cm_optimal[0, 1] + 1e-6)
            precision_optimal = precision_score(y_label, y_pred_optimal_binary, zero_division=0)


            if self.experiment:
                self.experiment.log_curve("test_roc curve", fpr, tpr)
                self.experiment.log_curve("test_pr curve", recall_pr_curve, prec_pr_curve)

            if pair_bce:
                self._write_test_predictions(data_loader, pair_smiles, pair_proteins, y_label, y_pred,
                                             pair_bce, thred_optim)

            return auroc, auprc, f1_optimal, sensitivity_optimal, specificity_optimal, accuracy_optimal, eval_loss, thred_optim, precision_optimal

        else:
            # iter1 - FIXED (SW-03): choose the operating threshold here, on validation. train()
            # promotes it to self.best_thred whenever this epoch becomes the best one.
            self.last_val_thred = self._optimal_threshold(y_label, y_pred)
            return auroc, auprc, eval_loss, accuracy_05, precision_05, recall_05, f1_05

    # iter1 - FIXED (SW-03): threshold search, moved out of the test branch so it runs on
    # validation scores.
    # iter2 - FIXED (SW-02): prevalence-aware precision, was P=N-assuming.
    # roc_curve gives rates, not counts: tpr = TP/P and fpr = FP/N. Precision is TP/(TP+FP),
    # so it must be reconstituted with the actual class counts of the set the threshold is
    # being selected on - here the validation fold, per SW-03. The old tpr/(tpr+fpr) form is
    # that expression with P and N cancelled out, which only holds when P == N. On BindingDB
    # (42.0% positive) it overstated precision and pulled the chosen threshold too low.
    def _optimal_threshold(self, y_label, y_pred):
        fpr, tpr, thresholds = roc_curve(y_label, y_pred)

        n_pos = float(np.sum(np.asarray(y_label) == 1))     # P in this validation set
        n_neg = float(len(y_label) - n_pos)                 # N in this validation set

        precision_at_threshold = (tpr * n_pos) / (tpr * n_pos + fpr * n_neg + 1e-6)
        f1_at_threshold = 2 * precision_at_threshold * tpr / (tpr + precision_at_threshold + 1e-6)

        # iter2 - FIXED (CO-05): sklearn sentinel is first, not last.
        # roc_curve prepends a (fpr=0, tpr=0) operating point whose threshold is inf, so the old
        # [:-1] dropped a genuine threshold and kept the sentinel. When every validation score is
        # identical roc_curve returns just [inf, score] and that surviving sentinel became the
        # selected threshold, collapsing every later prediction to negative. The dropped point
        # predicts nothing positive, so its F1 is always 0 and it can never be the optimum.
        valid_f1_at_threshold = f1_at_threshold[1:]
        valid_thresholds = thresholds[1:]

        if valid_f1_at_threshold.size > 0:
            return float(valid_thresholds[np.argmax(valid_f1_at_threshold)])
        return 0.5

    def _write_test_predictions(self, data_loader, smiles, proteins, labels, probs, bce, thred):
        """ablation-rank-loss: per-pair test predictions, same columns as
        result/failure_analysis/residual_cold_drug_test.csv. The test loader is unshuffled, so
        the k-th prediction is dataset position k and row_idx is its test.csv row."""
        list_ids = getattr(data_loader.dataset, "list_IDs", None)
        row_idx = list(list_ids[:len(probs)]) if list_ids is not None else list(range(len(probs)))
        drug_ids, prot_ids = self.entity_ids if self.entity_ids is not None else ({}, {})
        # iter7 S-04: report the true target, not the fixed stand-in the model was fed
        protein_input = "real"
        if self.report_proteins is not None:
            fed = hashlib.md5(proteins[0].encode("utf-8")).hexdigest()[:8] if proteins else "?"
            protein_input = f"fixed:{fed}"
            proteins = [self.report_proteins.get(r, p) for r, p in zip(row_idx, proteins)]
        out = pd.DataFrame({
            "row_idx": row_idx,
            "drug_id": [drug_ids.get(x, "") for x in smiles],
            "smiles": smiles,
            "protein_id": [prot_ids.get(x, "") for x in proteins],
            "sequence": proteins,
            "label": np.asarray(labels).astype(int),
            "prob": probs,
        })
        out["pred"] = (out["prob"] >= thred).astype(int)
        out["bce_loss"] = bce
        # iter7 S-02: structure coverage of the target, over the span the model actually
        # retains. 0.0 for a sequence-only protein; blank only if the Foldseek output was
        # missing at launch. Keyed by md5(sequence), the key every cache in this repo uses.
        if self.struct_coverage:
            out["structure_coverage"] = [
                self.struct_coverage.get(hashlib.md5(s.encode("utf-8")).hexdigest(), np.nan)
                for s in proteins
            ]
            missing = int(out["structure_coverage"].isna().sum())
            if missing:
                print(f"Warning: {missing} test proteins had no structure-coverage entry")
        else:
            out["structure_coverage"] = np.nan
        out["protein_input"] = protein_input
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, "test_predictions.csv")
        out.to_csv(path, index=False)
        print(f"Wrote {len(out)} per-pair test predictions to {path}")

    # iter7 S-03: ESM-2 650M and ChemBERTa are frozen - pinned to eval(), run under
    # no_grad(), never updated - but they are submodules of CMA, so state_dict() carries
    # them and every best_model.pth was ~2.8 GB of weights identical to the files in
    # esm2_model/ and chemberta_model/. requires_grad cannot be used to filter them: it is
    # still True on those parameters (they simply never receive gradients), so the frozen
    # modules are named explicitly here. Reload with strict=False - CMA.__init__ already
    # restores both encoders from --esm_path / --chemberta_path.
    FROZEN_PREFIXES = ("protein_extractor.model.", "chemberta_encoder.model.")

    @classmethod
    def _trainable_state(cls, state):
        return {k: v for k, v in state.items() if not k.startswith(cls.FROZEN_PREFIXES)}

    def _save_trainable(self, state, path, atomic=False):
        trainable = self._trainable_state(state)
        target = f"{path}.tmp" if atomic else path
        torch.save(trainable, target)
        if atomic:
            os.replace(target, path)
        return len(state) - len(trainable)

    # iter1 - FIXED (CO-02): puts the current-epoch weights back after the best-epoch test pass
    def _restore_live_weights(self, live_state):
        if live_state is not None:
            self.model.load_state_dict(live_state)

    def save_result(self):
        os.makedirs(self.output_dir, exist_ok=True)

        # iter1 - FIXED (CO-02): the best weights are a stored state_dict, not a second live model
        if self.config["RESULT"]["SAVE_MODEL"] and self.best_model_state is not None:
            # iter7 S-03: trainable parameters only, as for best_model.pth above
            self._save_trainable(self.best_model_state,
                                 os.path.join(self.output_dir, f"best_model_epoch_{self.best_epoch}.pth"))
            self._save_trainable(self.model.state_dict(),
                                 os.path.join(self.output_dir, f"model_epoch_{self.current_epoch}.pth"))

        state = {
            "train_epoch_loss": self.train_loss_epoch,
            "val_epoch_loss": self.val_loss_epoch,
            "test_metrics": self.test_metrics,
            "config": self.config,
            "best_epoch": self.best_epoch
        }
        if self.use_rank:
            state["rank_log"] = self.rank_log
        if self.is_da:
            state["train_model_loss"] = self.train_model_loss_epoch
            state["train_da_loss"] = self.train_da_loss_epoch
            state["da_init_epoch"] = self.da_init_epoch
        torch.save(state, os.path.join(self.output_dir, f"result_metrics.pt"))

        val_prettytable_file = os.path.join(self.output_dir, "valid_markdowntable.txt")
        test_prettytable_file = os.path.join(self.output_dir, "test_markdowntable.txt")
        train_prettytable_file = os.path.join(self.output_dir, "train_markdowntable.txt")
        with open(val_prettytable_file, 'w') as fp:
            fp.write(self.val_table.get_string())
        with open(test_prettytable_file, 'w') as fp:
            fp.write(self.test_table.get_string())
        with open(train_prettytable_file, "w") as fp:
            fp.write(self.train_table.get_string())

    # iter1 - FIXED (SW-06): ReverseLayerF was applied twice (once with self.alpha, once with the
    # decayed lambda). Each application negates the gradient, so the two cancelled and no
    # reversal happened at all. Applied exactly once now, with alpha, as standard CDAN does.
    def _compute_entropy_weights(self, logits):
        entropy = entropy_logits(logits)
        if self.current_epoch >= self.da_init_epoch:
             entropy = ReverseLayerF.apply(entropy, self.alpha)

        entropy_w = 1.0 + torch.exp(-entropy)

        return entropy_w


    def train_epoch(self):
        self.model.train()
        loss_epoch = 0
        num_batches = len(self.train_dataloader)
        for i, (v_d, smiles_sequences, v_p, labels) in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {self.current_epoch} Training")):
            self.step += 1
            v_d = v_d.to(self.device)
            labels = labels.float().to(self.device)

            self.optim.zero_grad()

            v_d_fused_aligned, v_p_out, f_pooled, score = self.model(v_d, smiles_sequences, v_p, mode="train")

            if self.n_class == 1:
                n, loss = binary_cross_entropy(score, labels)
            else:
                n, loss = cross_entropy_logits(score, labels)

            loss.backward()
            self.optim.step()
            loss_epoch += loss.item()
            if self.experiment:
                self.experiment.log_metric("train_step model loss", loss.item(), step=self.step)

        loss_epoch = loss_epoch / num_batches
        print(f'Training at Epoch {self.current_epoch} with training loss {loss_epoch:.4f}')
        return loss_epoch

    def _next_rank_batch(self):
        """Next loader-B batch. Re-iterating the DataLoader (not itertools.cycle, which would
        cache and replay the first pass) makes every new pass re-draw the protein order and
        the per-protein pair selection."""
        try:
            return next(self._rank_iter)
        except StopIteration:
            self._rank_iter = iter(self.rank_dataloader)
            self._rank_passes += 1
            return next(self._rank_iter)

    def train_rank_epoch(self):
        """ablation-rank-loss: per optimiser step
             a. loader-A batch (the unchanged random loader): BCE, backward
             b. loader-B batch (protein-grouped):            BCE + LAMBDA * ranking, backward
             c. one optimiser step on the accumulated gradients
        Batch A's tensors are released before batch B is loaded, so only one batch is resident
        at a time. The epoch length is len(loader A); every epoch starts a fresh loader-B pass."""
        self.model.train()
        num_batches = len(self.train_dataloader)
        self._rank_iter = iter(self.rank_dataloader)
        self._rank_passes = 1
        bce_a_sum = bce_b_sum = rank_sum = 0.0
        proteins_sum = steps_with_rank = 0
        proteins_seen = set()   # distinct loader-B protein ids this epoch

        for i, (v_d, smiles_sequences, v_p, labels) in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {self.current_epoch} Training")):
            self.step += 1
            self.optim.zero_grad()

            # a. loader A
            v_d = v_d.to(self.device)
            labels = labels.float().to(self.device)
            score = self.model(v_d, smiles_sequences, v_p, mode="train")[3]
            loss_a = binary_cross_entropy(score, labels)[1]
            loss_a.backward()
            bce_a_sum += loss_a.item()
            del v_d, smiles_sequences, v_p, labels, score, loss_a

            # b. loader B
            v_d_b, smiles_b, v_p_b, labels_b, protein_ids_b = self._next_rank_batch()
            v_d_b = v_d_b.to(self.device)
            labels_b = labels_b.float().to(self.device)
            score_b = self.model(v_d_b, smiles_b, v_p_b, mode="train")[3]
            bce_b = binary_cross_entropy(score_b, labels_b)[1]
            rank_b, n_proteins = within_protein_ranking_loss(score_b, labels_b, protein_ids_b,
                                                             loss_type=self.rank_loss_type,
                                                             temperature=self.rank_temperature)
            loss_b = bce_b + self.rank_lambda * rank_b
            loss_b.backward()
            bce_b_sum += bce_b.item()
            proteins_seen.update(protein_ids_b.tolist())
            if n_proteins > 0:
                rank_sum += rank_b.item()
                proteins_sum += n_proteins
                steps_with_rank += 1
            del v_d_b, smiles_b, v_p_b, labels_b, protein_ids_b, score_b, bce_b, rank_b, loss_b

            # c. one step on the summed gradients
            self.optim.step()

        bce_a = bce_a_sum / num_batches
        bce_b = bce_b_sum / num_batches
        rank = rank_sum / steps_with_rank if steps_with_rank else float("nan")
        self.rank_log["bce_a"].append(bce_a)
        self.rank_log["bce_b"].append(bce_b)
        self.rank_log["rank"].append(rank)
        self.rank_log["proteins"].append(proteins_sum)
        self.rank_log["unique_proteins"].append(len(proteins_seen))
        self.rank_log["steps_with_rank"].append(steps_with_rank)
        self.rank_log["b_passes"].append(self._rank_passes)
        print(f"Training at Epoch {self.current_epoch} with training loss {bce_a:.4f} "
              f"| loader B: BCE {bce_b:.4f}, rank ({self.rank_loss_type}) {rank:.4f}, "
              f"{proteins_sum} protein terms over {steps_with_rank}/{num_batches} steps "
              f"(mean {proteins_sum / max(steps_with_rank, 1):.2f}/step, {len(proteins_seen)} distinct proteins), "
              f"{self._rank_passes} loader-B pass(es) started")
        return bce_a, bce_b, rank, proteins_sum

    def train_da_epoch(self):
        self.model.train()
        if self.domain_dmm:
            self.domain_dmm.train()

        total_loss_epoch = 0
        model_loss_epoch = 0
        da_loss_epoch = 0
        da_loss_D_epoch = 0

        epoch_lamb_da = self.da_lambda_decay() if self.current_epoch >= self.da_init_epoch else 0.0
        if self.experiment:
             self.experiment.log_metric("train_epoch da lambda", epoch_lamb_da, epoch=self.current_epoch)


        num_batches = len(self.train_dataloader)
        for i, (batch_s, batch_t) in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {self.current_epoch} DA Training")):
            self.step += 1

            # iter1 - FIXED (C-01, C-02): MultiDataLoader now yields one collated batch per wrapped
            # loader, so batch_s / batch_t are already the 4-tuples from graph_collate_func. The old
            # batch_s[0] indexing tried to unpack a single DGLGraph into four names.
            v_d_s, smiles_sequences_s, v_p_s_strings, labels_s = batch_s

            v_d_s = v_d_s.to(self.device)
            labels_s = labels_s.float().to(self.device)


            v_d_t, smiles_sequences_t, v_p_t_strings, _ = batch_t


            v_d_t = v_d_t.to(self.device)


            if self.current_epoch >= self.da_init_epoch:
                 self.optim_da.zero_grad()

                 with torch.no_grad():
                      v_d_s_fused_aligned_detach, v_p_s_out_detach, f_pooled_s_detach, score_s_detach = self.model(v_d_s, smiles_sequences_s, v_p_s_strings, mode="train")

                      v_d_t_fused_aligned_detach, v_p_t_out_detach, f_pooled_t_detach, score_t_detach = self.model(v_d_t, smiles_sequences_t, v_p_t_strings, mode="train")

                 softmax_output_s_detach = torch.nn.Softmax(dim=1)(score_s_detach)
                 softmax_output_t_detach = torch.nn.Softmax(dim=1)(score_t_detach)

                 h_s_detach = torch.bmm(f_pooled_s_detach.unsqueeze(2), softmax_output_s_detach.unsqueeze(1)).view(-1, self.cdan_h_dim)
                 h_t_detach = torch.bmm(f_pooled_t_detach.unsqueeze(2), softmax_output_t_detach.unsqueeze(1)).view(-1, self.cdan_h_dim)

                 if self.random_layer:
                     if isinstance(self.random_layer, nn.Linear):
                          h_s_detach = self.random_layer(h_s_detach)
                          h_t_detach = self.random_layer(h_t_detach)
                     elif isinstance(self.random_layer, RandomLayer):
                         h_s_detach = self.random_layer.forward([f_pooled_s_detach, softmax_output_s_detach])
                         h_t_detach = self.random_layer.forward([f_pooled_t_detach, softmax_output_t_detach])

                     else:
                         pass


                 adv_output_src_score_detach = self.domain_dmm(h_s_detach)
                 adv_output_tgt_score_detach = self.domain_dmm(h_t_detach)

                 if self.use_da_entropy:
                      entropy_src_detach = entropy_logits(score_s_detach)
                      entropy_tgt_detach = entropy_logits(score_t_detach)
                      src_weight_detach = entropy_src_detach / (torch.sum(entropy_src_detach) + 1e-6)
                      tgt_weight_detach = entropy_tgt_detach / (torch.sum(entropy_tgt_detach) + 1e-6)
                 else:
                     src_weight_detach = None
                     tgt_weight_detach = None

                 domain_label_src = torch.zeros(self.batch_size).long().to(self.device)
                 domain_label_tgt = torch.ones(self.batch_size).long().to(self.device)

                 n_src_da_detach, loss_cdan_src_detach = cross_entropy_logits(adv_output_src_score_detach, domain_label_src, src_weight_detach)
                 n_tgt_da_detach, loss_cdan_tgt_detach = cross_entropy_logits(adv_output_tgt_score_detach, domain_label_tgt, tgt_weight_detach)

                 loss_D = loss_cdan_src_detach + loss_cdan_tgt_detach

                 loss_D.backward()
                 self.optim_da.step()
                 da_loss_D_epoch += loss_D.item()


            self.optim.zero_grad()

            v_d_s_fused_aligned, v_p_s_out, f_pooled_s, score_s = self.model(v_d_s, smiles_sequences_s, v_p_s_strings, mode="train")

            # iter1 - FIXED (C-04): the supervised DTI loss was missing outright - model_loss was
            # read four times below but never assigned (NameError), and labels_s was unpacked and
            # moved to the device and then never used. This is the classification objective that
            # total_loss = model_loss + lambda * da_loss is supposed to be built on.
            if self.n_class == 1:
                n_s, model_loss = binary_cross_entropy(score_s, labels_s)
            else:
                n_s, model_loss = cross_entropy_logits(score_s, labels_s)

            softmax_output_s = torch.nn.Softmax(dim=1)(score_s)

            v_d_t_fused_aligned, v_p_t_out, f_pooled_t, score_t = self.model(v_d_t, smiles_sequences_t, v_p_t_strings, mode="train")
            softmax_output_t = torch.nn.Softmax(dim=1)(score_t)

            h_s = torch.bmm(f_pooled_s.unsqueeze(2), softmax_output_s.unsqueeze(1)).view(-1, self.cdan_h_dim)
            h_t = torch.bmm(f_pooled_t.unsqueeze(2), softmax_output_t.unsqueeze(1)).view(-1, self.cdan_h_dim)

            reverse_h_s = ReverseLayerF.apply(h_s, epoch_lamb_da)
            reverse_h_t = ReverseLayerF.apply(h_t, epoch_lamb_da)

            if self.random_layer:
                 if isinstance(self.random_layer, nn.Linear):
                     input_D_s = self.random_layer(reverse_h_s)
                     input_D_t = self.random_layer(reverse_h_t)
                 elif isinstance(self.random_layer, RandomLayer):
                     input_D_s = self.random_layer.forward([f_pooled_s, softmax_output_s])
                     input_D_t = self.random_layer.forward([f_pooled_t, softmax_output_t])
                 else:
                     input_D_s = reverse_h_s
                     input_D_t = reverse_h_t
            else:
                 input_D_s = reverse_h_s
                 input_D_t = reverse_h_t


            domain_label_source_reversed = torch.ones(self.batch_size).long().to(self.device)
            domain_label_target_reversed = torch.zeros(self.batch_size).long().to(self.device)

            if self.use_da_entropy:
                 entropy_src = entropy_logits(score_s)
                 entropy_tgt = entropy_logits(score_t)
                 src_weight = self._compute_entropy_weights(score_s)
                 tgt_weight = self._compute_entropy_weights(score_t)
                 src_weight = src_weight / (torch.sum(src_weight) + 1e-6)
                 tgt_weight = tgt_weight / (torch.sum(tgt_weight) + 1e-6)
            else:
                 src_weight = None
                 tgt_weight = None


            n_src_da_model, loss_cdan_src_model = cross_entropy_logits(self.domain_dmm(input_D_s), domain_label_source_reversed, src_weight)
            n_tgt_da_model, loss_cdan_tgt_model = cross_entropy_logits(self.domain_dmm(input_D_t), domain_label_target_reversed, tgt_weight)

            da_loss_model_objective = loss_cdan_src_model + loss_cdan_tgt_model


            if self.current_epoch >= self.da_init_epoch:
                total_loss = model_loss + epoch_lamb_da * da_loss_model_objective
                da_loss_value = da_loss_model_objective.item()
            else:
                total_loss = model_loss
                da_loss_value = 0.0

            total_loss.backward()
            self.optim.step()

            total_loss_epoch += total_loss.item()
            model_loss_epoch += model_loss.item()
            da_loss_epoch += da_loss_value

            if self.experiment:
                self.experiment.log_metric("train_step model loss", model_loss.item(), step=self.step)
                self.experiment.log_metric("train_step total loss", total_loss.item(), step=self.step)
                if self.current_epoch >= self.da_init_epoch:
                    self.experiment.log_metric("train_step da loss (Model Objective)", da_loss_value, step=self.step)
                    self.experiment.log_metric("train_step da loss (Discriminator Objective)", loss_D.item() if self.current_epoch >= self.da_init_epoch else 0.0, step=self.step)


        total_loss_epoch /= num_batches
        model_loss_epoch /= num_batches
        da_loss_epoch /= num_batches
        da_loss_D_epoch /= num_batches

        if self.current_epoch < self.da_init_epoch:
            print(f'Training at Epoch {self.current_epoch} with model training loss {total_loss_epoch:.4f}')
        else:
            print(f'Training at Epoch {self.current_epoch} model training loss {model_loss_epoch:.4f}'
                  + f", DA loss (Model Obj) {da_loss_epoch:.4f}, DA loss (D Obj) {da_loss_D_epoch:.4f}"
                  + f", total training loss {total_loss_epoch:.4f}, DA lambda {epoch_lamb_da:.4f}")

        return total_loss_epoch, model_loss_epoch, da_loss_epoch, epoch_lamb_da