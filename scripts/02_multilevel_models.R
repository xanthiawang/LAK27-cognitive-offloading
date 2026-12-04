# Three-level logistic models (turns in conversations, student-assignment pairs and students).
# Run from the repository root after scripts/01_descriptives_agreement.py:  Rscript scripts/02_multilevel_models.R
library(lme4)
d <- read.csv('results/model_data.csv')
d$course <- factor(d$course); d$semester <- factor(d$semester)
ctrl <- glmerControl(optimizer = 'bobyqa', optCtrl = list(maxfun = 200000))
re <- '(1|student_id) + (1|student_assignment) + (1|conversation_id)'
shares <- function(f) { v <- as.data.frame(VarCorr(f)); tot <- sum(v$vcov) + pi^2/3
  data.frame(level = c(v$grp, 'turn (residual)'), variance = c(v$vcov, pi^2/3), share = round(c(v$vcov, pi^2/3)/tot, 4)) }
or_table <- function(f) { b <- coef(summary(f)); cbind(b, OR = exp(b[, 1]), lo = exp(b[, 1] - 1.96*b[, 2]), hi = exp(b[, 1] + 1.96*b[, 2])) }
for (y in c('co', 'co3', 'co1')) {
  cat('\n==========', y, '==========\n')
  f0 <- glmer(as.formula(paste(y, '~ 1 +', re)), data = d, family = binomial, control = ctrl)
  cat('\nVARIANCE SHARES (latent scale)\n'); print(shares(f0))
  f1 <- glmer(as.formula(paste(y, '~ first + logpos + course + semester +', re)), data = d, family = binomial, control = ctrl)
  cat('\nFIXED EFFECTS (first turn, per doubling of position after turn 2)\n'); print(or_table(f1))
  f1n <- update(f1, . ~ . - course)
  cat('\nASSIGNMENT LIKELIHOOD-RATIO TEST\n'); print(anova(f1n, f1))
  cat('\nCONVERGENCE\n'); print(lapply(list(f0, f1, f1n), function(f) f@optinfo$conv$lme4))
}
cat('\n'); print(sessionInfo())
