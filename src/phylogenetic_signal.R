#!/usr/bin/env Rscript
# Blomberg's K and PGLS phylogenetic signal tests, marine MT cohort.
#
# Tests whether (a) per-species classification accuracy and (b) per-species
# mean SST show phylogenetic signal, and (c) whether a habitat-type effect
# on SST survives after controlling for phylogenetic non-independence via
# PGLS, compared to plain OLS. This tests the habitat-to-temperature
# relationship only. It does not correct the habitat classifier for ancestry.
#
# Inputs:
#   results/phylogeny/cohort_tree.nwk        (Open Tree of Life induced subtree)
#   results/phylogeny/ott_id_mapping.csv     (query name -> matched taxon name)
#   results/species_level_analysis.csv       (per-species accuracy, from robust CV)
#   data/processed/integrated_v2.csv         (per-record habitat/SST; the marine and
#                                             diadromous rows form the modelled cohort)
#
# Output:
#   results/phylogeny/blombergs_k_results.csv
#   results/phylogeny/pgls_vs_ols_comparison.csv
#
# Usage:
#   Rscript src/phylogenetic_signal.R

suppressPackageStartupMessages({
  library(ape)
  library(phytools)
  library(caper)
  library(nlme)
  library(dplyr)
  library(readr)
})

# Repository root: the parent of this script's directory when run with
# Rscript, otherwise the working directory.
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
ROOT <- if (length(script_arg) == 1) {
  normalizePath(file.path(dirname(sub("^--file=", "", script_arg)), ".."))
} else {
  getwd()
}
setwd(ROOT)

cat("Loading tree and mappings...\n")
tree <- read.tree("results/phylogeny/cohort_tree.nwk")
mapping <- read_csv("results/phylogeny/ott_id_mapping.csv", show_col_types = FALSE)

cat(sprintf("Tree: %d tips\n", length(tree$tip.label)))

# OTL tip labels look like "Gadus_morhua_ott123456" — strip the trailing ott id.
tree$tip.label <- gsub("_ott[0-9]+$", "", tree$tip.label)
tree$tip.label <- gsub("_", " ", tree$tip.label)

# Map matched_name (OTL's canonical name) back to our query_name (binomial in our data)
name_map <- setNames(mapping$query_name, mapping$matched_name)
matched_tips <- tree$tip.label %in% names(name_map)
cat(sprintf("Tips matching our species list: %d / %d\n", sum(matched_tips), length(tree$tip.label)))

tree <- keep.tip(tree, tree$tip.label[matched_tips])
tree$tip.label <- name_map[tree$tip.label]

# OTL synthetic tree has no branch lengths by default — assign Grafen's
# branch lengths (rank-based, a standard, defensible substitute when true
# divergence times aren't available for a mixed, distantly-related cohort).
if (is.null(tree$edge.length)) {
  cat("No branch lengths in source tree — assigning Grafen's branch lengths\n")
  tree <- compute.brlen(tree, method = "Grafen")
}
# Some OTL subtrees have zero-length or negative branches after pruning; force positive.
tree$edge.length[tree$edge.length <= 0] <- 1e-6

cat(sprintf("Final tree: %d tips, ultrametric=%s\n", length(tree$tip.label), is.ultrametric(tree)))

# ── Load trait data ──────────────────────────────────────────────────────────
species_acc <- read_csv("results/species_level_analysis.csv", show_col_types = FALSE)

df <- read_csv("data/processed/integrated_v2.csv", show_col_types = FALSE)
df <- df %>% filter(sst_mean_c_status == "biooracle_sampled",
                     origin %in% c("marine", "diadromous"),
                     habitat_type %in% c("coastal_estuarine", "open_ocean", "polar"))
df$binomial <- sapply(strsplit(df$organism, " "), function(x) paste(x[1:2], collapse = " "))

species_sst <- df %>%
  group_by(binomial) %>%
  summarise(mean_sst = mean(as.numeric(sst_mean_c), na.rm = TRUE),
            habitat_mode = names(sort(table(habitat_type), decreasing = TRUE))[1],
            .groups = "drop")

traits <- species_acc %>%
  select(binomial, mean_accuracy, n_records) %>%
  inner_join(species_sst, by = "binomial") %>%
  filter(binomial %in% tree$tip.label)

cat(sprintf("Species with both tree placement and trait data: %d\n", nrow(traits)))
dropped <- setdiff(species_acc$binomial, traits$binomial)
if (length(dropped) > 0) {
  cat(sprintf("Dropped (no tree placement or no trait data): %s\n",
              paste(dropped, collapse = ", ")))
}

tree <- keep.tip(tree, traits$binomial)
traits <- traits[match(tree$tip.label, traits$binomial), ]
stopifnot(all(traits$binomial == tree$tip.label))

# ── Blomberg's K ──────────────────────────────────────────────────────────────
cat("\n=== Blomberg's K ===\n")

acc_vec <- setNames(traits$mean_accuracy, traits$binomial)
sst_vec <- setNames(traits$mean_sst, traits$binomial)

# The K p-values come from nsim = 999 tip randomizations. Seed them so that
# reruns write identical results.
set.seed(20260906)
k_acc <- phylosig(tree, acc_vec, method = "K", test = TRUE, nsim = 999)
k_sst <- phylosig(tree, sst_vec, method = "K", test = TRUE, nsim = 999)

cat(sprintf("Classification accuracy: K = %.4f, p = %.4f\n", k_acc$K, k_acc$P))
cat(sprintf("Mean SST (true environment): K = %.4f, p = %.4f\n", k_sst$K, k_sst$P))

k_results <- data.frame(
  trait = c("classification_accuracy", "mean_sst"),
  n_species = nrow(traits),
  K = c(k_acc$K, k_sst$K),
  p_value = c(k_acc$P, k_sst$P)
)
write_csv(k_results, "results/phylogeny/blombergs_k_results.csv")
cat("Saved -> results/phylogeny/blombergs_k_results.csv\n")

# ── PGLS vs OLS: does habitat predict SST, controlling for phylogeny? ────────
cat("\n=== PGLS vs OLS: habitat_mode predicting mean_sst ===\n")

traits <- as.data.frame(traits)
traits$habitat_mode <- factor(traits$habitat_mode)

ols <- lm(mean_sst ~ habitat_mode, data = traits)
ols_summary <- summary(ols)
cat("\n-- OLS (no phylogenetic correction) --\n")
print(ols_summary)

comp_data <- comparative.data(phy = tree, data = traits, names.col = "binomial",
                               vcv = TRUE, warn.dropped = TRUE)
pgls_model <- pgls(mean_sst ~ habitat_mode, data = comp_data, lambda = "ML")
pgls_summary <- summary(pgls_model)
cat("\n-- PGLS (phylogenetic correction, lambda estimated by ML) --\n")
print(pgls_summary)

comparison <- data.frame(
  model = c("OLS", "PGLS"),
  r_squared = c(ols_summary$r.squared, pgls_summary$r.squared),
  f_statistic = c(ols_summary$fstatistic[1], pgls_summary$fstatistic[1]),
  p_value = c(
    pf(ols_summary$fstatistic[1], ols_summary$fstatistic[2], ols_summary$fstatistic[3], lower.tail = FALSE),
    pgls_summary$fstatistic["value"] |> (\(f) pf(f, pgls_summary$fstatistic["numdf"], pgls_summary$fstatistic["dendf"], lower.tail = FALSE))()
  ),
  lambda = c(NA, pgls_model$param["lambda"])
)
write_csv(comparison, "results/phylogeny/pgls_vs_ols_comparison.csv")
cat("\nSaved -> results/phylogeny/pgls_vs_ols_comparison.csv\n")
print(comparison)

cat("\nDone.\n")
