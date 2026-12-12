#!/usr/bin/env Rscript
# Blomberg's K and PGLS tests of phylogenetic signal, for the marine MT cohort.
#
# This script does three tests:
#   1. Does the classification accuracy of each species show phylogenetic
#      signal? The script uses Blomberg's K.
#   2. Does the mean SST of each species show phylogenetic signal? The script
#      uses Blomberg's K.
#   3. Is an effect of habitat type on SST still present after PGLS controls
#      for the phylogenetic non-independence of the species? The script
#      compares PGLS with plain OLS.
# The PGLS test examines the habitat-to-temperature relationship only. It does
# not correct the habitat classifier for ancestry.
#
# Inputs:
#   results/phylogeny/cohort_tree.nwk: the induced subtree from Open Tree of Life.
#   results/phylogeny/ott_id_mapping.csv: the query name and the matched taxon name.
#   results/species_level_analysis.csv: the accuracy of each species, from the
#     repeated CV.
#   data/processed/integrated_v2.csv: the habitat and the SST of each record. The
#     marine and diadromous rows are the modelled cohort.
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

# Find the repository root. With Rscript, the root is the parent of the
# directory of this script. Otherwise, the root is the working directory.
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

# An OTL tip label has the form "Gadus_morhua_ott123456". Remove the ott id at the end.
tree$tip.label <- gsub("_ott[0-9]+$", "", tree$tip.label)
tree$tip.label <- gsub("_", " ", tree$tip.label)

# Change each matched_name, which is the OTL canonical name, to its query_name.
# The query_name is the binomial in our data.
name_map <- setNames(mapping$query_name, mapping$matched_name)
matched_tips <- tree$tip.label %in% names(name_map)
cat(sprintf("Tips matching our species list: %d / %d\n", sum(matched_tips), length(tree$tip.label)))

tree <- keep.tip(tree, tree$tip.label[matched_tips])
tree$tip.label <- name_map[tree$tip.label]

# The OTL synthetic tree has no branch lengths by default. Give it Grafen
# branch lengths, which come from the rank of each node. They are a standard
# substitute when the true divergence times are not available for a mixed,
# distantly related cohort.
if (is.null(tree$edge.length)) {
  cat("The source tree has no branch lengths. The script gives it Grafen branch lengths.\n")
  tree <- compute.brlen(tree, method = "Grafen")
}
# After the script removes tips, some OTL subtrees have branches with a length
# of zero or less. Make these lengths positive.
tree$edge.length[tree$edge.length <= 0] <- 1e-6

cat(sprintf("Final tree: %d tips, ultrametric=%s\n", length(tree$tip.label), is.ultrametric(tree)))

# ── Load the trait data ──────────────────────────────────────────────────────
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

# The K p-values come from nsim = 999 random permutations of the tips. Set the
# seed, so that each run writes the same results.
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

# ── PGLS and OLS: does habitat predict SST when phylogeny is controlled? ─────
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
