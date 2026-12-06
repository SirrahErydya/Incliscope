from lightning.pytorch.callbacks import Callback
import numpy as np
from incliscope.utils import visualization as vis


class DiagnosticVisualizationCallback(Callback):
    def dcmdn_diagnostics(self, model):
        crps_dcmdn = np.array(model.test_losses)
        p_dcmdn = np.array(model.target_likelihoods)

        # PIT plot
        pit = vis.make_histogram(np.array(list(map(lambda t, p : p.cdf(t.mus).flatten().cpu(), model.targets, model.predictions))), xlabel="CDF at Target", num_bins=50)
        model.logger.experiment.add_image("DCMDN PIT", pit, dataformats="HWC")

        # Percentile scores
        crps_dcmdn_90 = np.percentile(crps_dcmdn, 90.)
        p_dcmdn_90 = np.percentile(p_dcmdn, 90.)
        model.logger.experiment.add_scalar("DCMDN CRPS (90. percentile): ", crps_dcmdn_90)
        model.logger.experiment.add_scalar("DCMDN Target Likelihoods (90. percentile): ", p_dcmdn_90)

        # Histogram Plots
        num_bins = 20
        crps_samples = [(crps_dcmdn, "DCMDN", (0, 0, 1, 0.7))]
        p_samples = [(p_dcmdn, "DCMDN", (0, 0, 1, 0.7))]
        p_hist = vis.make_histogram(p_samples, xlabel="Target Likelihoods", num_bins=num_bins)
        model.logger.experiment.add_image("DCMDN Target Likelihood Distribution", p_hist, dataformats="HWC")
        testloss_hist = vis.make_histogram(crps_samples, xlabel="{0} (deg)".format(model.loss_function),
                                           num_bins=num_bins)
        model.logger.experiment.add_image("DCMDN {0} Distribution".format(model.loss_function), testloss_hist,
                                          dataformats="HWC")

        # Tensorboard Histograms
        #model.logger.experiment.add_histogram("L1 Error Histogram", np.array(model.test_l1s))
        #model.logger.experiment.add_histogram("{0} Histogram".format(model.loss_function), np.array(model.test_losses))

        # Heatmaps
        test_heatmap = vis.probability_density_heatmap(model.targets, model.predictions)
        model.logger.experiment.add_image("Summed Probability Density (MDG Prediction)", test_heatmap,
                                          dataformats="HWC")

    def isofit_diagnostics(self, model):
        crps_iso = np.array(model.iso_test_losses)
        p_iso = np.array(model.iso_target_likelihoods)

        # PIT plot
        iso_pit_samples = np.array(list(map(lambda t, p : p.cdf(t.mus).flatten().cpu(), model.targets, model.photometries)))
        inset_samples = np.delete(iso_pit_samples, np.where(iso_pit_samples < 0.1))
        inset_samples = np.delete(inset_samples, np.where(inset_samples > 0.9))
        iso_pit = vis.make_histogram(iso_pit_samples, xlabel="CDF at Target", num_bins=50, inset_samples=inset_samples)
        model.logger.experiment.add_image("Benchmark PIT", iso_pit, dataformats="HWC")

        # Percentile scores
        crps_iso_90 = np.percentile(crps_iso, 90.)
        p_iso_90 = np.percentile(p_iso, 90.)
        model.logger.experiment.add_scalar("Benchmark CRPS (90. percentile): ", crps_iso_90)
        model.logger.experiment.add_scalar("Benchmark Target Likelihood (90. percentile): ", p_iso_90)

        model.logger.experiment.add_scalar("Failed Isofits:", model.isofit_failed)

        # Histogram Plots
        num_bins = 20
        crps_samples = [(crps_iso, "Benchmark method", (0, 1, 0, 0.7))]
        p_samples = [(p_iso, "Benchmark method", (0, 1, 0, 0.7))]
        p_hist = vis.make_histogram(p_samples, xlabel="Target Likelihoods", num_bins=num_bins)
        model.logger.experiment.add_image("Benchmark Target Likelihood Distribution", p_hist, dataformats="HWC")
        testloss_hist = vis.make_histogram(crps_samples, xlabel="{0} (deg)".format(model.loss_function),
                                           num_bins=num_bins)
        model.logger.experiment.add_image("Benchmark {0} Distribution".format(model.loss_function), testloss_hist,
                                          dataformats="HWC")

        # Tensorboard Histograms
        #model.logger.experiment.add_histogram("Isofit L1 Error Histogram", np.array(model.iso_l1_losses))
        #model.logger.experiment.add_histogram("Isofit {0} Histogram".format(model.loss_function),
                                              #np.array(model.iso_test_losses))
        # Heatmaps
        iso_heatmap = vis.probability_density_heatmap(model.targets, model.photometries)
        model.logger.experiment.add_image("Summed Probability Density (Benchmark)", iso_heatmap,
                                          dataformats="HWC")

    def on_test_end(self, trainer, model):
        crps_dcmdn = np.array(model.test_losses)
        crps_iso = np.array(model.iso_test_losses)
        p_dcmdn = np.array(model.target_likelihoods)
        p_iso = np.array(model.iso_target_likelihoods)

        # DCMDN diagnostics
        self.dcmdn_diagnostics(model)

        if model.photometry:
            # Isofit disgnostics
            self.isofit_diagnostics(model)

            # Combi Histogram Plots
            num_bins = 20
            crps_samples = [(crps_dcmdn, "DCMDN", (0,0,1,1.0)),
                            (crps_iso, "Benchmark method", (0,1,0,0.5))]
            p_samples = [(p_dcmdn, "DCMDN", (0,0,1,1.0)),
                          (p_iso, "Benchmark method", (0,1,0,0.5))]
            p_hist = vis.make_histogram(p_samples, xlabel="Target Likelihood", num_bins=num_bins)
            model.logger.experiment.add_image("Target Likelihood Distribution", p_hist, dataformats="HWC")
            testloss_hist = vis.make_histogram(crps_samples, xlabel="{0} (deg)".format(model.loss_function), num_bins=num_bins)
            model.logger.experiment.add_image("{0} Distribution".format(model.loss_function), testloss_hist, dataformats="HWC")
