use crate::{
    node::{Context, category_level_order, sorted_category_levels},
    selection::{self, SelectionMode},
    *,
};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Missing values routed by their flag code (GUIDE M variables): a missing
/// value goes left exactly when its code is in `left`. Missing values with
/// no code, or with a code unseen in training, go right.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MissingCodes {
    pub flag: usize,
    pub left: Vec<String>,
}
impl MissingCodes {
    fn goes_left(&self, row: &[Value]) -> bool {
        missing_code(row, Some(self.flag)).is_some_and(|code| self.left.iter().any(|l| l == code))
    }
}
fn route_missing(codes: &Option<MissingCodes>, missing_left: bool, row: &[Value]) -> bool {
    codes.as_ref().map_or(missing_left, |c| c.goes_left(row))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Split {
    Linear {
        features: [usize; 2],
        coefficients: [f64; 2],
        threshold: f64,
        missing_left: bool,
    },
    Numeric {
        feature: usize,
        threshold: f64,
        missing_left: bool,
        /// Overrides `missing_left` for features with a missing-value flag.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing_codes: Option<MissingCodes>,
    },
    Categorical {
        feature: usize,
        left_categories: Vec<String>,
        known_categories: Vec<String>,
        missing_left: bool,
        unknown_left: bool,
        /// Overrides `missing_left` for features with a missing-value flag.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing_codes: Option<MissingCodes>,
    },
    /// Missing values go left; with `missing_codes`, only those codes do.
    Missing {
        feature: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing_codes: Option<MissingCodes>,
    },
    Periodic {
        feature: usize,
        start: f64,
        end: f64,
        period: f64,
        missing_left: bool,
    },
    /// A cut on a node's first discriminant coordinate, the weighted sum of
    /// `terms`; missing values take the node means stored in the terms.
    Discriminant {
        terms: Vec<Term>,
        coefficients: Vec<f64>,
        threshold: f64,
    },
}
impl Split {
    pub fn feature(&self) -> usize {
        match self {
            Self::Linear { features, .. } => features[0],
            Self::Discriminant { terms, .. } => terms[0].feature,
            Self::Numeric { feature, .. }
            | Self::Categorical { feature, .. }
            | Self::Missing { feature, .. }
            | Self::Periodic { feature, .. } => *feature,
        }
    }
    pub fn goes_left(&self, row: &[Value]) -> bool {
        let v = &row[self.feature()];
        match self {
            Self::Discriminant {
                terms,
                coefficients,
                threshold,
            } => {
                terms
                    .iter()
                    .zip(coefficients)
                    .map(|(t, a)| a * t.value(row))
                    .sum::<f64>()
                    <= *threshold
            }
            Self::Linear {
                features,
                coefficients,
                threshold,
                missing_left,
            } => row[features[0]]
                .number()
                .zip(row[features[1]].number())
                .map(|(a, b)| a * coefficients[0] + b * coefficients[1] <= *threshold)
                .unwrap_or(*missing_left),
            Self::Missing { missing_codes, .. } => {
                v.is_missing() && route_missing(missing_codes, true, row)
            }
            Self::Numeric {
                threshold,
                missing_left,
                missing_codes,
                ..
            } => v
                .number()
                .map(|x| x <= *threshold)
                .unwrap_or_else(|| route_missing(missing_codes, *missing_left, row)),
            Self::Categorical {
                left_categories,
                known_categories,
                missing_left,
                unknown_left,
                missing_codes,
                ..
            } => {
                if let Some(s) = v.label_str() {
                    if !known_categories.iter().any(|c| *c == s) {
                        *unknown_left
                    } else {
                        left_categories.iter().any(|c| *c == s)
                    }
                } else {
                    route_missing(missing_codes, *missing_left, row)
                }
            }
            Self::Periodic {
                start,
                end,
                period,
                missing_left,
                ..
            } => v
                .number()
                .map(|x| {
                    let x = x.rem_euclid(*period);
                    if start <= end {
                        x > *start && x <= *end
                    } else {
                        x > *start || x <= *end
                    }
                })
                .unwrap_or(*missing_left),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectionDiagnostic {
    pub feature: usize,
    pub chi_square: f64,
    pub degrees_of_freedom: usize,
    pub p_value: f64,
    pub importance_p_value: f64,
    /// Natural log of p_value. Absent in models saved before reference4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_p_value: Option<f64>,
    /// Natural log of the main/interaction probability used for importance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance_log_p_value: Option<f64>,
    pub interaction_with: Option<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Node {
    pub id: usize,
    pub sample_count: usize,
    pub weight_sum: f64,
    /// Training loss divided by total training weight, if this node is collapsed.
    pub risk: f64,
    pub impurity: f64,
    pub model: LeafModel,
    pub diagnostics: Vec<SelectionDiagnostic>,
    pub split: Option<Split>,
    pub left: Option<Box<Node>>,
    pub right: Option<Box<Node>>,
}
impl Node {
    pub fn leaves(&self) -> usize {
        match (&self.left, &self.right) {
            (Some(l), Some(r)) => l.leaves() + r.leaves(),
            _ => 1,
        }
    }
    pub fn depth(&self) -> usize {
        match (&self.left, &self.right) {
            (Some(l), Some(r)) => 1 + l.depth().max(r.depth()),
            _ => 0,
        }
    }
    pub fn leaf<'a>(&'a self, row: &[Value]) -> &'a Node {
        match (&self.split, &self.left, &self.right) {
            (Some(s), Some(l), Some(r)) => {
                if s.goes_left(row) {
                    l.leaf(row)
                } else {
                    r.leaf(row)
                }
            }
            _ => self,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tree {
    pub root: Node,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FitReport {
    pub training_rows: usize,
    pub excluded_rows: usize,
    pub unpruned_leaves: usize,
    pub fitted_leaves: usize,
    pub selected_alpha: f64,
    pub pruning_scores: Vec<crate::pruning::PruningScore>,
    pub out_of_bag_loss: Option<f64>,
    pub out_of_bag_rows: usize,
    pub warnings: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FittedModel {
    pub format_version: u32,
    pub algorithm_version: String,
    pub schema: Vec<FeatureSchema>,
    pub classes: Vec<String>,
    pub options: FitOptions,
    pub input: Option<CsvOptions>,
    pub requires_exposure: bool,
    pub ensemble: Option<EnsembleOptions>,
    /// Present for boosted models, whose trees add up on the link scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boosting: Option<crate::BoostedModel>,
    pub trees: Vec<Tree>,
    pub report: FitReport,
}
impl FittedModel {
    pub fn fit(data: &Dataset, options: &FitOptions) -> Result<Self> {
        Self::fit_with_validation(data, options, None)
    }
    pub fn fit_with_validation(
        data: &Dataset,
        options: &FitOptions,
        validation: Option<&Dataset>,
    ) -> Result<Self> {
        options.validate()?;
        data.validate(&options.task)?;
        if validation.is_some() && options.pruning != Pruning::Validation {
            return Err(invalid("a validation dataset requires validation pruning"));
        }
        let converted = flags_as_categories(data, options);
        let data = converted.as_ref().unwrap_or(data);
        let converted_validation = validation.and_then(|v| flags_as_categories(v, options));
        let validation = converted_validation.as_ref().or(validation);
        validate_supported(data, options)?;
        let ids = data.active_rows();
        let ctx = Context::new(data, options, &ids, None)?;
        let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
        let mut next_id = 0;
        let tree = Tree {
            root: grow(&ctx, &ids, 0, &mut next_id, &mut rng, SelectionMode::Fit),
        };
        validate_node(&tree.root, &data.schema, ctx.classes.len(), options, 0)?;
        let mut report = FitReport {
            training_rows: ids.len(),
            excluded_rows: data.rows.len() - ids.len(),
            unpruned_leaves: tree.root.leaves(),
            ..FitReport::default()
        };
        if ctx.classifying() && ids.iter().any(|&i| data.weight(i) != 1.0) {
            report.warnings.push("Positive classification weights are treated as 1, following GUIDE; zero-weight rows are excluded.".into());
        }
        let mut tree = crate::pruning::prune(tree, &ctx, validation, &mut report)?;
        ctx.finalize_probabilities(&mut tree.root);
        report.fitted_leaves = tree.root.leaves();
        collect_warnings(&tree.root, &mut report.warnings);
        let model = Self {
            format_version: 1,
            algorithm_version: ALGORITHM_VERSION.into(),
            schema: data.schema.clone(),
            classes: ctx.classes.clone(),
            options: options.clone(),
            input: None,
            requires_exposure: !data.offsets.is_empty(),
            ensemble: None,
            boosting: None,
            trees: vec![tree],
            report,
        };
        model.validate()?;
        Ok(model)
    }
    pub fn predict(&self, rows: &[Vec<Value>]) -> Result<Vec<Prediction>> {
        self.predict_with_offsets(rows, None)
    }
    pub fn predict_with_offsets(
        &self,
        rows: &[Vec<Value>],
        offsets: Option<&[f64]>,
    ) -> Result<Vec<Prediction>> {
        self.validate()?;
        if self.requires_exposure && offsets.is_none() {
            return Err(invalid(
                "this model was fitted with exposure; provide prediction offsets",
            ));
        }
        if offsets.is_some_and(|v| v.len() != rows.len()) {
            return Err(invalid("one exposure is required per prediction row"));
        }
        if offsets.is_some()
            && !matches!(
                self.options.task,
                Task::Regression {
                    loss: Loss::Poisson
                }
            )
        {
            return Err(invalid("prediction offsets require Poisson regression"));
        }
        let loss = if let Task::Regression { loss } = &self.options.task {
            loss.clone()
        } else {
            Loss::SquaredError
        };
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                crate::data::validate_row(&self.schema, row)?;
                let offset = offsets.map(|o| o[i]).unwrap_or(1.0);
                if !offset.is_finite() || offset <= 0.0 {
                    return Err(invalid("prediction exposure must be positive and finite"));
                }
                let p = self.predict_one(row, offset, &loss);
                if let Prediction::Regression { value } = &p
                    && !value.is_finite()
                {
                    return Err(invalid(
                        "prediction overflow; check feature ranges and exposure",
                    ));
                }
                Ok(p)
            })
            .collect()
    }
    pub(crate) fn predict_one(&self, row: &[Value], offset: f64, loss: &Loss) -> Prediction {
        if let Some(boosted) = &self.boosting {
            return self.boosted_prediction(boosted, row, offset);
        }
        if matches!(loss, Loss::DualQuantile { .. }) {
            let mut lower = 0.0;
            let mut upper = 0.0;
            for t in &self.trees {
                if let LeafModel::Quantiles {
                    lower: lo,
                    upper: hi,
                } = &t.root.leaf(row).model
                {
                    lower += lo / self.trees.len() as f64;
                    upper += hi / self.trees.len() as f64;
                }
            }
            Prediction::Quantiles { lower, upper }
        } else if self.classes.is_empty() {
            let value = self
                .trees
                .iter()
                .map(|t| t.root.leaf(row).model.scalar(row, offset, loss) / self.trees.len() as f64)
                .sum();
            Prediction::Regression { value }
        } else {
            let mut p = vec![0.0; self.classes.len()];
            for t in &self.trees {
                if let Some(probabilities) = t.root.leaf(row).model.class_probabilities(row) {
                    for (a, b) in p.iter_mut().zip(probabilities.iter()) {
                        *a += b / self.trees.len() as f64;
                    }
                }
            }
            let c = if self.ensemble.is_none() {
                // Validated classification trees hold classification leaves.
                self.trees[0]
                    .root
                    .leaf(row)
                    .model
                    .predicted_class(row)
                    .unwrap()
            } else {
                // Validated classification models have at least one class.
                (0..p.len())
                    .min_by(|&a, &b| {
                        let cost = |j| {
                            p.iter()
                                .enumerate()
                                .map(|(i, v)| {
                                    v * self
                                        .options
                                        .class_costs
                                        .as_ref()
                                        .map(|c| c[i][j])
                                        .unwrap_or(if i == j { 0.0 } else { 1.0 })
                                })
                                .sum::<f64>()
                        };
                        cost(a).total_cmp(&cost(b)).then(a.cmp(&b))
                    })
                    .unwrap()
            };
            Prediction::Classification {
                label: self.classes[c].clone(),
                probabilities: self.classes.iter().cloned().zip(p).collect(),
            }
        }
    }
    pub fn to_json(&self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }
    pub fn from_json(input: &str) -> Result<Self> {
        let model: Self = serde_json::from_str(input)?;
        model.validate()?;
        Ok(model)
    }
    pub fn validate(&self) -> Result<()> {
        if self.format_version != 1 {
            return Err(invalid("unsupported model format_version"));
        }
        self.options.validate()?;
        crate::data::validate_schema(&self.schema)?;
        if self.trees.is_empty() {
            return Err(invalid("model has no trees"));
        }
        let score_leaves = self.trees.iter().all(|t| {
            all_leaves(
                &t.root,
                &|m| matches!(m, LeafModel::Score { value } if value.is_finite()),
            )
        });
        let any_score = self
            .trees
            .iter()
            .any(|t| !all_leaves(&t.root, &|m| !matches!(m, LeafModel::Score { .. })));
        if let Some(b) = &self.boosting {
            let outputs = if self.classes.len() > 2 {
                self.classes.len()
            } else {
                1
            };
            b.options.validate()?;
            if self.ensemble.is_some()
                || b.rounds == 0
                || b.rounds > b.options.rounds
                || b.base_scores.len() != outputs
                || b.base_scores.iter().any(|s| !s.is_finite())
                || self.trees.len() != b.rounds * outputs
                || !score_leaves
            {
                return Err(invalid("saved boosting configuration is inconsistent"));
            }
        } else if any_score {
            return Err(invalid("score leaves require boosting metadata"));
        } else if let Some(e) = &self.ensemble {
            if e.trees != self.trees.len()
                || !e.sample_fraction.is_finite()
                || e.sample_fraction <= 0.0
                || e.sample_fraction > 1.0
            {
                return Err(invalid("saved ensemble configuration is inconsistent"));
            }
        } else if self.trees.len() != 1 {
            return Err(invalid("multiple trees require ensemble metadata"));
        }
        if self.requires_exposure
            && !matches!(
                self.options.task,
                Task::Regression {
                    loss: Loss::Poisson
                }
            )
        {
            return Err(invalid("exposure metadata requires Poisson regression"));
        }
        if matches!(self.options.task, Task::Classification) == self.classes.is_empty() {
            return Err(invalid("model classes do not match task"));
        }
        if self.classes.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("class labels must be unique and sorted"));
        }
        if self
            .options
            .class_priors
            .as_ref()
            .is_some_and(|p| p.len() != self.classes.len())
        {
            return Err(invalid("saved class priors do not match class labels"));
        }
        if let Some(c) = &self.options.class_costs {
            let k = self.classes.len();
            if c.len() != k
                || c.iter().enumerate().any(|(i, r)| {
                    r.len() != k || r.iter().any(|v| !v.is_finite() || *v < 0.0) || r[i] != 0.0
                })
            {
                return Err(invalid("invalid saved classification costs"));
            }
        }
        for tree in &self.trees {
            let mut pending = vec![&tree.root];
            let mut ids = std::collections::BTreeSet::new();
            while let Some(n) = pending.pop() {
                if !ids.insert(n.id) {
                    return Err(invalid("node IDs must be unique within a tree"));
                }
                if let Some(l) = &n.left {
                    pending.push(l);
                }
                if let Some(r) = &n.right {
                    pending.push(r);
                }
            }
            validate_node(
                &tree.root,
                &self.schema,
                self.classes.len(),
                &self.options,
                0,
            )?;
        }
        Ok(())
    }
}
/// Whether every leaf model under `n` satisfies `f`.
fn all_leaves(n: &Node, f: &dyn Fn(&LeafModel) -> bool) -> bool {
    match (&n.left, &n.right) {
        (Some(l), Some(r)) => all_leaves(l, f) && all_leaves(r, f),
        _ => f(&n.model),
    }
}
pub(crate) fn collect_warnings(n: &Node, w: &mut Vec<String>) {
    if matches!(
        n.model,
        LeafModel::Linear {
            converged: false,
            ..
        }
    ) && !w.iter().any(|s| s.contains("convergence tolerance"))
    {
        w.push("At least one iterative node fit did not meet convergence tolerance; inspect before inference.".into());
    }
    if let Some(l) = &n.left {
        collect_warnings(l, w);
    }
    if let Some(r) = &n.right {
        collect_warnings(r, w);
    }
}
/// Code subsets are enumerated exhaustively.
const MAX_MISSING_CODES: usize = 10;
/// GUIDE turns missing-value flags into categorical B variables, split on
/// and fitted as dummies, for multiple-linear and stepwise node models
/// ("M variables changed to B"). Other node models keep them as flags.
pub(crate) fn flags_as_categories(data: &Dataset, options: &FitOptions) -> Option<Dataset> {
    if !matches!(
        options.node_model,
        NodeModel::Linear | NodeModel::Stepwise { .. }
    ) || !data.schema.iter().any(|s| s.role == Role::Flag)
    {
        return None;
    }
    let mut converted = data.clone();
    for s in &mut converted.schema {
        if s.role == Role::Flag {
            s.role = Role::Both;
            s.flags = None;
            s.feature_type = FeatureType::Categorical;
        }
    }
    Some(converted)
}
pub(crate) fn validate_supported(data: &Dataset, options: &FitOptions) -> Result<()> {
    for (j, flag) in flag_columns(&data.schema).into_iter().enumerate() {
        let Some(flag) = flag else { continue };
        if !matches!(
            options.node_model,
            NodeModel::Constant | NodeModel::Polynomial { .. }
        ) {
            return Err(invalid(
                "missing-value flags require constant, polynomial, linear or stepwise node models",
            ));
        }
        let codes: std::collections::BTreeSet<_> = data
            .rows
            .iter()
            .filter(|row| row[j].is_missing())
            .filter_map(|row| missing_code(row, Some(flag)))
            .collect();
        if codes.len() > MAX_MISSING_CODES {
            return Err(invalid(format!(
                "flag {} has {} missing-value codes; at most {MAX_MISSING_CODES} are supported",
                data.schema[flag].name,
                codes.len()
            )));
        }
    }
    if options.node_model.discriminant_splits()
        && data.schema.iter().any(|s| {
            !matches!(s.role, Role::Excluded)
                && (matches!(s.feature_type, FeatureType::Periodic { .. }) || !s.role.fits())
        })
    {
        return Err(invalid(
            "lda node models use numeric and categorical features with role fit or both; exclude other features",
        ));
    }
    if options.node_model != NodeModel::Constant && !data.schema.iter().any(|s| s.role.fits()) {
        return Err(invalid(
            "nonconstant node models require at least one feature with role fit or both",
        ));
    }
    Ok(())
}
pub(crate) fn validate_node(
    n: &Node,
    schema: &[FeatureSchema],
    classes: usize,
    options: &FitOptions,
    depth: usize,
) -> Result<()> {
    if depth > 64 {
        return Err(invalid("model exceeds depth limit"));
    }
    if !n.risk.is_finite()
        || !n.impurity.is_finite()
        || !n.weight_sum.is_finite()
        || n.sample_count == 0
        || n.weight_sum <= 0.0
    {
        return Err(invalid("invalid node statistics"));
    }
    match &n.model {
        LeafModel::Discriminant(d) => {
            if options.node_model != NodeModel::Lda || !d.is_valid(schema, classes) {
                return Err(invalid("invalid lda leaf"));
            }
        }
        LeafModel::Quantiles { lower, upper } => {
            if classes != 0
                || !lower.is_finite()
                || !upper.is_finite()
                || lower > upper
                || !matches!(
                    options.task,
                    Task::Regression {
                        loss: Loss::DualQuantile { .. }
                    }
                )
            {
                return Err(invalid("invalid dual-quantile node"));
            }
        }
        LeafModel::Classification {
            probabilities,
            predicted_class,
        } => {
            if probabilities.len() != classes
                || *predicted_class >= classes
                || probabilities.iter().any(|p| !p.is_finite() || *p < 0.0)
                || (probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-8
            {
                return Err(invalid("invalid class probabilities"));
            }
        }
        LeafModel::Score { value } => {
            if !value.is_finite() {
                return Err(invalid("invalid boosted leaf score"));
            }
        }
        LeafModel::Constant { value } => {
            if classes != 0
                || !value.is_finite()
                || matches!(options.task, Task::Regression {loss: Loss::Poisson} if *value<0.0)
                || matches!(options.task, Task::Regression {loss: Loss::Logistic} if !(0.0..=1.0).contains(value))
                || matches!(
                    options.task,
                    Task::Regression {
                        loss: Loss::DualQuantile { .. }
                    }
                )
            {
                return Err(invalid("invalid regression leaf"));
            }
        }
        LeafModel::Linear {
            intercept,
            coefficients,
            terms,
            loss,
            prediction_bounds,
            ..
        } => {
            if classes != 0
                || options.node_model == NodeModel::Constant
                || !matches!(&options.task,Task::Regression {loss:expected} if loss==expected)
                || !intercept.is_finite()
                || coefficients.len() != terms.len()
                || coefficients.iter().any(|b| !b.is_finite())
                || prediction_bounds.is_none() != options.prediction_truncation.is_none()
                || prediction_bounds.as_ref().is_some_and(|b| {
                    !b.lower.is_finite() || !b.upper.is_finite() || b.lower > b.upper
                })
                || terms.iter().any(|t| {
                    t.feature >= schema.len()
                        || t.power == 0
                        || t.power > 6
                        || !t.center.is_finite()
                        || !t.scale.is_finite()
                        || t.scale <= 0.0
                        || !t.impute.is_finite()
                        || !schema[t.feature].role.fits()
                        || (!t.missing_indicator
                            && t.category.is_some()
                                != matches!(
                                    schema[t.feature].feature_type,
                                    FeatureType::Categorical
                                ))
                })
            {
                return Err(invalid("invalid linear node model"));
            }
        }
    }
    if n.diagnostics.iter().any(|d| {
        d.feature >= schema.len()
            || d.interaction_with.is_some_and(|j| j >= schema.len())
            || !d.p_value.is_finite()
            || !(0.0..=1.0).contains(&d.p_value)
            || !d.importance_p_value.is_finite()
            || !(0.0..=1.0).contains(&d.importance_p_value)
            || d.log_p_value.is_some_and(|p| !p.is_finite() || p > 0.0)
            || d.importance_log_p_value
                .is_some_and(|p| !p.is_finite() || p > 0.0)
            || !d.chi_square.is_finite()
    }) {
        return Err(invalid("invalid selection diagnostics"));
    }
    match (&n.split, &n.left, &n.right) {
        (None, None, None) => {}
        (
            Some(Split::Discriminant {
                terms,
                coefficients,
                threshold,
            }),
            Some(l),
            Some(r),
        ) => {
            if !options.node_model.discriminant_splits()
                || !crate::discriminant::valid_terms(terms, schema)
                || coefficients.len() != terms.len()
                || coefficients.iter().any(|x| !x.is_finite())
                || !threshold.is_finite()
            {
                return Err(invalid("invalid discriminant split"));
            }
            validate_node(l, schema, classes, options, depth + 1)?;
            validate_node(r, schema, classes, options, depth + 1)?;
        }
        (Some(s), Some(l), Some(r)) => {
            if s.feature() >= schema.len() || !schema[s.feature()].role.splits() {
                return Err(invalid("split feature outside schema"));
            }
            match s {
                Split::Linear {
                    features,
                    coefficients,
                    threshold,
                    ..
                } if features.iter().any(|&j| {
                    j >= schema.len()
                        || !schema[j].role.splits()
                        || !matches!(schema[j].feature_type, FeatureType::Numeric)
                }) || coefficients.iter().any(|x| !x.is_finite())
                    || !threshold.is_finite() =>
                {
                    return Err(invalid("invalid linear split"));
                }
                Split::Numeric { threshold, .. } if !threshold.is_finite() => {
                    return Err(invalid("nonfinite threshold"));
                }
                Split::Numeric { feature, .. }
                    if !matches!(schema[*feature].feature_type, FeatureType::Numeric) =>
                {
                    return Err(invalid("numeric split requires numeric feature"));
                }
                Split::Categorical {
                    feature,
                    left_categories,
                    known_categories,
                    ..
                } if !matches!(schema[*feature].feature_type, FeatureType::Categorical)
                    || left_categories
                        .iter()
                        .any(|v| !known_categories.contains(v)) =>
                {
                    return Err(invalid("invalid categorical split metadata"));
                }
                Split::Numeric {
                    feature,
                    missing_codes: Some(c),
                    ..
                }
                | Split::Categorical {
                    feature,
                    missing_codes: Some(c),
                    ..
                }
                | Split::Missing {
                    feature,
                    missing_codes: Some(c),
                } if c.flag >= schema.len()
                    || schema[c.flag].role != Role::Flag
                    || schema[c.flag].flags.as_ref() != Some(&schema[*feature].name) =>
                {
                    return Err(invalid("split missing codes must use the feature's flag"));
                }
                Split::Periodic {
                    start, end, period, ..
                } if !start.is_finite()
                    || !end.is_finite()
                    || !period.is_finite()
                    || *period <= 0.0 =>
                {
                    return Err(invalid("invalid periodic split"));
                }
                _ => {}
            }
            validate_node(l, schema, classes, options, depth + 1)?;
            validate_node(r, schema, classes, options, depth + 1)?;
        }
        _ => return Err(invalid("split and child nodes must appear together")),
    }
    Ok(())
}

pub(crate) fn grow(
    ctx: &Context<'_>,
    ids: &[usize],
    depth: usize,
    next_id: &mut usize,
    rng: &mut ChaCha8Rng,
    mode: SelectionMode,
) -> Node {
    if ctx.options.node_model.discriminant_splits() {
        return crate::discriminant::grow(ctx, ids, depth, next_id);
    }
    let model = ctx.fit_leaf(ids);
    let risk = ctx.risk(&model, ids) / ctx.root_weight;
    let impurity = ctx.impurity(&model, ids);
    let mut node = Node {
        id: *next_id,
        sample_count: ids.len(),
        weight_sum: ids.iter().map(|&i| ctx.weights[i]).sum(),
        risk,
        impurity,
        model,
        diagnostics: vec![],
        split: None,
        left: None,
        right: None,
    };
    *next_id += 1;
    // A regression node whose responses (and exposures) are all equal is
    // terminal, as in GUIDE. Its Poisson deviance can round above zero and
    // pass the gain check.
    let constant_response = !ctx.classifying()
        && ids
            .windows(2)
            .all(|w| ctx.y[w[0]] == ctx.y[w[1]] && ctx.data.offset(w[0]) == ctx.data.offset(w[1]));
    if depth >= ctx.options.max_depth
        || ids.len() < 2 * ctx.options.min_samples_leaf
        || (depth > 0 && ids.len() == 2 * ctx.options.min_samples_leaf)
        || impurity / ctx.root_weight <= ctx.options.min_gain
        || constant_response
        || (mode == SelectionMode::Importance && importance_stops(ctx, ids))
    {
        return node;
    }
    let mut features: Vec<usize> = ctx
        .data
        .schema
        .iter()
        .enumerate()
        .filter(|(_, s)| s.role.splits())
        .map(|(j, _)| j)
        .collect();
    if let Some(m) = ctx.options.mtry {
        features.shuffle(rng);
        features.truncate(m);
        features.sort_unstable();
    }
    let selection = selection::select(ctx, ids, &node.model, &features, mode);
    // Where interaction tests did not run, GUIDE stops nodes at depth 4 and
    // below whose selected variable is not significant at the level for the
    // largest of K independent 1-df chi-squares: p > 1 - (1 - alpha)^(1/K).
    if mode == SelectionMode::Fit
        && depth >= 4
        && !selection.pair_tested
        && let Some(log_p) = selection
            .features
            .first()
            .and_then(|&j| selection.diagnostics.iter().find(|d| d.feature == j))
            .and_then(|d| d.log_p_value)
    {
        let k = ctx.split_variable_count() as f64;
        let level = -((1.0 - ctx.options.significance_level).ln() / k).exp_m1();
        if log_p > level.ln() {
            node.diagnostics = selection.diagnostics;
            return node;
        }
    }
    node.diagnostics = selection.diagnostics;
    // With constant leaves, GUIDE runs the two-level search for a selected
    // pair at every depth, including the last level, where the children will
    // not be split, and takes the parent's cuts from its fixed grid. Other
    // node models keep the search to nodes whose children can split, with
    // every cut; their native rule is unverified.
    let constant = matches!(ctx.options.node_model, NodeModel::Constant);
    let pair = selection.pair
        && mode == SelectionMode::Fit
        && (constant || depth + 1 < ctx.options.max_depth);
    let pair_grid = pair && constant;
    let split_candidates = if let Some(p) = &selection.linear {
        let values: Vec<Option<f64>> = ids
            .iter()
            .map(|&i| {
                ctx.data.rows[i][p.features[0]]
                    .number()
                    .zip(ctx.data.rows[i][p.features[1]].number())
                    .map(|(a, b)| a * p.coefficients[0] + b * p.coefficients[1])
            })
            .collect();
        let mut observed: Vec<f64> = values.iter().flatten().copied().collect();
        observed.sort_by(f64::total_cmp);
        observed.dedup();
        let cuts = reduce(
            observed
                .windows(2)
                .map(|x| {
                    let mid = x[0] / 2.0 + x[1] / 2.0;
                    if mid >= x[1] { x[0] } else { mid }
                })
                .collect(),
            ctx.options.max_split_candidates,
        );
        let directions = if values.iter().any(Option::is_none) {
            vec![false, true]
        } else {
            vec![false]
        };
        cuts.into_iter()
            .flat_map(|threshold| {
                directions.iter().map(move |&missing_left| Split::Linear {
                    features: p.features,
                    coefficients: p.coefficients,
                    threshold,
                    missing_left,
                })
            })
            .collect::<Vec<_>>()
    } else {
        selection
            .features
            .iter()
            .flat_map(|&j| candidates_sorted(ctx, ids, j, None, pair_grid))
            .collect()
    };
    // Candidates are scored independently, in parallel at large nodes; the
    // scan that keeps the best runs in candidate order, so ties resolve as
    // in a sequential search.
    // The classification lookahead sorts each child by the partner feature;
    // sorting the node once and splitting that order gives the same result.
    let presorted: Vec<Option<Vec<(f64, usize)>>> = selection
        .features
        .iter()
        .map(|&f| {
            (pair
                && ctx.classifying()
                && matches!(ctx.data.schema[f].feature_type, FeatureType::Numeric))
            .then(|| {
                let mut sorted: Vec<(f64, usize)> = ids
                    .iter()
                    .filter_map(|&i| ctx.data.rows[i][f].number().map(|x| (x, i)))
                    .collect();
                sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                sorted
            })
        })
        .collect();
    let exact = if pair {
        None
    } else {
        exact_candidates(ctx, ids, &split_candidates, impurity)
    };
    let indexed: Vec<(usize, &Split)> = split_candidates.iter().enumerate().collect();
    let scores = ordered_map(
        &indexed,
        ids.len() >= PARALLEL_MIN_ROWS,
        || (vec![], vec![]),
        |(left, right), &(k, split)| {
            if exact.as_ref().is_some_and(|e| !e[k]) {
                return None;
            }
            partition(ids, split, ctx.data, left, right);
            if !admissible(ctx, left, right) {
                return None;
            }
            let lm = ctx.fit_child(left);
            let rm = ctx.fit_child(right);
            let mut score = ctx.impurity(&lm, left) + ctx.impurity(&rm, right);
            if pair {
                // Pair selections hold two distinct features (a < b in selection).
                let (k, other) = selection
                    .features
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|(_, f)| *f != split.feature())
                    .unwrap();
                let (sorted_left, sorted_right) = match &presorted[k] {
                    Some(sorted) => {
                        let (l, r): (Vec<_>, Vec<_>) = sorted
                            .iter()
                            .partition(|&&(_, i)| split.goes_left(&ctx.data.rows[i]));
                        (Some(l), Some(r))
                    }
                    None => (None, None),
                };
                score = best_child_score(ctx, left, &lm, other, sorted_left)
                    + best_child_score(ctx, right, &rm, other, sorted_right);
            }
            Some((score, left.len(), right.len()))
        },
    );
    let mut best: Option<(usize, f64, usize, usize)> = None;
    for (k, (split, scored)) in split_candidates.iter().zip(scores).enumerate() {
        let Some((score, left, right)) = scored else {
            continue;
        };
        let j = split.feature();
        if score.is_finite()
            && best.is_none_or(|b| {
                let b_feature = split_candidates[b.0].feature();
                stats::strictly_less(score, b.1)
                    || (pair && j > b_feature && stats::less_or_close(score, b.1))
                    || (ctx.classifying()
                        && j == b_feature
                        && matches!(split, Split::Numeric { .. })
                        && stats::less_or_close(score, b.1)
                        && left.abs_diff(right) < b.2.abs_diff(b.3))
            })
        {
            best = Some((k, score, left, right));
        }
    }
    let best = best.map(|(k, score, ..)| {
        let split = split_candidates[k].clone();
        let (mut left, mut right) = (vec![], vec![]);
        partition(ids, &split, ctx.data, &mut left, &mut right);
        (split, left, right, score)
    });
    // GUIDE splits on the selected variable even when the best admissible
    // split leaves the loss unchanged, so `min_gain = 0` accepts zero gain
    // (up to roundoff). For classification it does not check the gain at all:
    // with priors or costs, count-weighted Gini can rise at a split whose
    // children predict different classes, and GUIDE keeps it; same-class
    // merging decides what survives. A positive `min_gain` remains strict.
    if let Some((mut split, left, right, score)) = best
        && (impurity - score > ctx.options.min_gain * ctx.root_weight
            || ((ctx.options.min_gain == 0.0 || mode == SelectionMode::Importance)
                && (ctx.classifying()
                    || matches!(
                        ctx.options.node_model,
                        NodeModel::Linear | NodeModel::Polynomial { .. }
                    )
                    // Their categorical cuts minimize another criterion, so the
                    // split loss can rise.
                    || matches!(ctx.loss, Loss::Quantile { .. } | Loss::DualQuantile { .. })
                    || stats::less_or_close(score, impurity))))
    {
        // Numeric cuts default to the right when missingness was not observed,
        // as confirmed by GUIDE 46.2/46.3 reference fixtures. Categorical cuts
        // also default right. Linear and periodic splits remain unverified.
        if !ids.iter().any(|&i| match &split {
            Split::Linear { features, .. } => {
                features.iter().any(|&j| ctx.data.rows[i][j].is_missing())
            }
            _ => ctx.data.rows[i][split.feature()].is_missing(),
        }) {
            match &mut split {
                Split::Linear { missing_left, .. } | Split::Periodic { missing_left, .. } => {
                    *missing_left = left.len() >= right.len()
                }
                Split::Numeric { .. }
                | Split::Categorical { .. }
                | Split::Missing { .. }
                | Split::Discriminant { .. } => {}
            }
        }
        let l = grow(ctx, &left, depth + 1, next_id, rng, mode);
        let r = grow(ctx, &right, depth + 1, next_id, rng, mode);
        // GUIDE 46.2/46.3 merge sibling leaves that predict the same class,
        // bottom-up, so a split survives only if its subtree changes a
        // prediction. Predicted classes already reflect priors and costs.
        // Importance growth keeps every split: its scores sum node statistics.
        if mode != SelectionMode::Fit || !same_class_leaves(&l, &r) {
            node.split = Some(split);
            node.left = Some(Box::new(l));
            node.right = Some(Box::new(r));
        }
    }
    node
}
/// GUIDE's importance trees leave a node unsplit when it has at most twice
/// the minimum node size, or, in classification, fewer than two cases
/// outside its most frequent class.
fn importance_stops(ctx: &Context<'_>, ids: &[usize]) -> bool {
    if ids.len() <= 2 * ctx.options.min_samples_leaf {
        return true;
    }
    if !ctx.classifying() {
        return false;
    }
    let mut counts = vec![0; ctx.classes.len()];
    for &i in ids {
        counts[ctx.y[i] as usize] += 1;
    }
    ids.len() - counts.iter().max().unwrap_or(&0) < 2
}
/// Nodes with at least this many rows search in parallel; smaller ones are
/// not worth the scheduling cost.
pub(crate) const PARALLEL_MIN_ROWS: usize = 512;
/// Maps `f` over `items`, in parallel when `parallel`, keeping their order.
/// Each worker gets its own scratch state from `init`.
pub(crate) fn ordered_map<T: Sync, S, R: Send>(
    items: &[T],
    parallel: bool,
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, &T) -> R + Sync + Send,
) -> Vec<R> {
    if parallel {
        items.par_iter().map_init(init, f).collect()
    } else {
        let mut state = init();
        items.iter().map(|x| f(&mut state, x)).collect()
    }
}
fn same_class_leaves(left: &Node, right: &Node) -> bool {
    match (&left.model, &right.model) {
        (
            LeafModel::Classification {
                predicted_class: a, ..
            },
            LeafModel::Classification {
                predicted_class: b, ..
            },
        ) => left.split.is_none() && right.split.is_none() && a == b,
        _ => false,
    }
}
/// The lowest impurity of the children of `ids` after one more split on `j`.
/// `sorted` optionally gives the rows' values of numeric `j` in order.
fn best_child_score(
    ctx: &Context<'_>,
    ids: &[usize],
    model: &LeafModel,
    j: usize,
    sorted: Option<Vec<(f64, usize)>>,
) -> f64 {
    let mut best = ctx.impurity(model, ids);
    if ids.len() < 2 * ctx.options.min_samples_leaf {
        return best;
    }
    if ctx.classifying() {
        let splits = candidates_sorted(ctx, ids, j, sorted.as_deref(), false);
        let mut sweep = ClassSweep::new(ctx, ids, j, sorted);
        for s in splits {
            if let Some(score) = sweep.score(&s) {
                best = best.min(score);
            }
        }
        return best;
    }
    let splits = candidates(ctx, ids, j);
    let exact = exact_candidates(ctx, ids, &splits, best);
    let (mut l, mut r) = (vec![], vec![]);
    for (k, s) in splits.iter().enumerate() {
        if exact.as_ref().is_some_and(|e| !e[k]) {
            continue;
        }
        partition(ids, s, ctx.data, &mut l, &mut r);
        if admissible(ctx, &l, &r) {
            best = best
                .min(ctx.impurity(&ctx.fit_child(&l), &l) + ctx.impurity(&ctx.fit_child(&r), &r));
        }
    }
    best
}
/// For squared-error constant leaves, which of `splits` to score exactly.
/// Numeric cuts are first scored approximately by `RegressionSweep`. A cut
/// whose approximate loss exceeds the lowest by more than a margin can
/// neither be the minimum nor win the candidate scan, whose ties are within
/// 64 ulps, so only the others are rescored exactly and results are
/// unchanged. The margin is 1e-6 of `scale` (the node's loss), covering the
/// sweep's rounding, plus a bound on the exact two-pass loss's own error:
/// its mean is off by at most about (n + 2) eps max|y|, which adds up to
/// W times that squared. Inadmissible cuts are skipped, as the exact path
/// skips them; other split kinds are always scored exactly. None when the
/// sweep does not apply.
fn exact_candidates(
    ctx: &Context<'_>,
    ids: &[usize],
    splits: &[Split],
    scale: f64,
) -> Option<Vec<bool>> {
    if ctx.classifying()
        || ctx.options.node_model != NodeModel::Constant
        || ctx.loss != Loss::SquaredError
    {
        return None;
    }
    let mut sweeps: BTreeMap<usize, RegressionSweep> = BTreeMap::new();
    let approximate: Vec<Option<Option<f64>>> = splits
        .iter()
        .map(|s| match s {
            Split::Numeric {
                feature,
                threshold,
                missing_left,
                missing_codes: None,
            } => Some(
                sweeps
                    .entry(*feature)
                    .or_insert_with(|| RegressionSweep::new(ctx, ids, *feature))
                    .score(ctx, *threshold, *missing_left),
            ),
            _ => None,
        })
        .collect();
    let lowest = approximate
        .iter()
        .flatten()
        .flatten()
        .copied()
        .filter(|a| a.is_finite())
        .fold(f64::INFINITY, f64::min);
    let weight: f64 = ids.iter().map(|&i| ctx.weights[i]).sum();
    let largest = ids.iter().map(|&i| ctx.y[i].abs()).fold(0.0, f64::max);
    let mean_error = (ids.len() + 2) as f64 * f64::EPSILON * largest;
    let margin = 1e-6 * scale.abs().max(lowest.abs()) + 4.0 * weight * mean_error * mean_error;
    Some(
        approximate
            .iter()
            .map(|a| match a {
                None => true,
                Some(None) => false,
                Some(Some(a)) => !a.is_finite() || *a <= lowest + margin,
            })
            .collect(),
    )
}
/// Weighted response moments of a set of rows (Welford, merged by Chan et
/// al.'s formula), with the counts that decide admissibility.
#[derive(Clone, Copy, Default)]
struct Moments {
    weight: f64,
    mean: f64,
    m2: f64,
    rows: usize,
    weighted: usize,
}
impl Moments {
    fn add(&mut self, y: f64, w: f64) {
        self.rows += 1;
        if w > 0.0 {
            self.weighted += 1;
            self.weight += w;
            let d = y - self.mean;
            self.mean += d * w / self.weight;
            self.m2 += w * d * (y - self.mean);
        }
    }
    fn merge(self, other: Self) -> Self {
        let weight = self.weight + other.weight;
        let (mean, m2) = if weight > 0.0 {
            let d = other.mean - self.mean;
            (
                self.mean + d * other.weight / weight,
                self.m2 + other.m2 + d * d * self.weight * other.weight / weight,
            )
        } else {
            (0.0, 0.0)
        };
        Self {
            weight,
            mean,
            m2,
            rows: self.rows + other.rows,
            weighted: self.weighted + other.weighted,
        }
    }
    fn admissible(&self, ctx: &Context<'_>) -> bool {
        self.rows >= ctx.options.min_samples_leaf && self.weighted > 0
    }
}
/// Approximate squared-error child losses of the numeric cuts of one feature,
/// from prefix and suffix moments of the rows sorted once.
struct RegressionSweep {
    values: Vec<f64>,
    prefix: Vec<Moments>,
    suffix: Vec<Moments>,
    missing: Moments,
}
impl RegressionSweep {
    fn new(ctx: &Context<'_>, ids: &[usize], j: usize) -> Self {
        // Moments of y - shift: the loss is unchanged, and rounding then scales
        // with the deviations rather than with the mean.
        let shift = ids.first().map_or(0.0, |&i| ctx.y[i]);
        let mut sorted = vec![];
        let mut missing = Moments::default();
        for &i in ids {
            let y = ctx.y[i] - shift;
            match ctx.data.rows[i][j].number() {
                Some(x) => sorted.push((x, y, ctx.weights[i])),
                None => missing.add(y, ctx.weights[i]),
            }
        }
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut prefix = vec![Moments::default(); sorted.len() + 1];
        for (k, &(_, y, w)) in sorted.iter().enumerate() {
            prefix[k + 1] = prefix[k];
            prefix[k + 1].add(y, w);
        }
        let mut suffix = vec![Moments::default(); sorted.len() + 1];
        for (k, &(_, y, w)) in sorted.iter().enumerate().rev() {
            suffix[k] = suffix[k + 1];
            suffix[k].add(y, w);
        }
        Self {
            values: sorted.iter().map(|p| p.0).collect(),
            prefix,
            suffix,
            missing,
        }
    }
    /// The approximate summed child loss of a cut, if both children are admissible.
    fn score(&self, ctx: &Context<'_>, threshold: f64, missing_left: bool) -> Option<f64> {
        let k = self.values.partition_point(|&x| x <= threshold);
        let (mut left, mut right) = (self.prefix[k], self.suffix[k]);
        if missing_left {
            left = left.merge(self.missing);
        } else {
            right = right.merge(self.missing);
        }
        (left.admissible(ctx) && right.admissible(ctx)).then_some(left.m2 + right.m2)
    }
}
fn admissible(ctx: &Context<'_>, l: &[usize], r: &[usize]) -> bool {
    // GUIDE's Poisson trees never leave a child without a positive count,
    // whose log rate would be minus infinity.
    let poisson = ctx.loss == Loss::Poisson;
    let usable = |ids: &[usize]| {
        ids.iter()
            .any(|&i| ctx.weights[i] > 0.0 && (!poisson || ctx.y[i] > 0.0))
    };
    l.len() >= ctx.options.min_samples_leaf
        && r.len() >= ctx.options.min_samples_leaf
        && usable(l)
        && usable(r)
}
/// Number of grid positions in GUIDE's fixed grid of parent cuts.
const NATIVE_CUT_GRID: usize = 102;
/// Most cuts GUIDE evaluates per variable in Poisson, quantile and polynomial trees.
const NATIVE_SCAN_CUTS: usize = 100;
/// Whether numerical cuts follow GUIDE's Poisson/quantile/polynomial scan.
fn native_cut_grid(ctx: &Context<'_>) -> bool {
    crate::node::uses_cut_scan(&ctx.loss, &ctx.options.node_model)
}
/// Observed left row counts of the cuts GUIDE evaluates on a variable with these
/// sorted observed `values`. GUIDE scans the node's rows with the `missing` ones
/// sorted first, so the missing block ends at a boundary of its own (count 0).
/// Step j of 100 aims at position `s - 1 + floor(j * span / 101)` and takes the
/// last boundary up to there, or else the next unused one, which is why a tied
/// or missing block is followed by consecutive cuts until the scan catches up.
/// The span is `rows - 2s`, or `rows - s` once any numeric split variable in the
/// data file has a missing value, whatever the node or the row's response.
fn native_cut_scan(
    values: &[f64],
    missing: usize,
    minimum: usize,
    missing_in_file: bool,
) -> Vec<usize> {
    let rows = values.len() + missing;
    let span = rows.saturating_sub(if missing_in_file {
        minimum
    } else {
        2 * minimum
    });
    let boundaries: Vec<usize> = (missing > 0)
        .then_some(missing)
        .into_iter()
        .chain(
            (1..values.len())
                .filter(|&k| values[k - 1] < values[k])
                .map(|k| missing + k),
        )
        .collect();
    let mut cuts = Vec::with_capacity(NATIVE_SCAN_CUTS);
    let mut next = 0;
    for step in 1..=NATIVE_SCAN_CUTS {
        let target = minimum.saturating_sub(1) + step * span / (NATIVE_SCAN_CUTS + 1);
        let reached = boundaries.partition_point(|&b| b <= target);
        let at = reached.saturating_sub(1).max(next);
        let Some(&position) = boundaries.get(at) else {
            break;
        };
        next = at + 1;
        cuts.push(position - missing);
    }
    cuts
}
/// Splits `ids` into `left` and `right`, keeping their order.
pub(crate) fn partition(
    ids: &[usize],
    split: &Split,
    data: &Dataset,
    left: &mut Vec<usize>,
    right: &mut Vec<usize>,
) {
    left.clear();
    right.clear();
    for &i in ids {
        if split.goes_left(&data.rows[i]) {
            left.push(i);
        } else {
            right.push(i);
        }
    }
}
/// What a classification leaf and its admissibility depend on: unweighted
/// class counts, the row count and the number of positively weighted rows.
struct ClassCounts {
    classes: Vec<f64>,
    rows: usize,
    weighted: usize,
}
impl ClassCounts {
    fn new(ctx: &Context<'_>) -> Self {
        Self {
            classes: vec![0.0; ctx.classes.len()],
            rows: 0,
            weighted: 0,
        }
    }
    fn clear(&mut self) {
        self.classes.fill(0.0);
        self.rows = 0;
        self.weighted = 0;
    }
    fn add(&mut self, ctx: &Context<'_>, i: usize) {
        self.classes[ctx.y[i] as usize] += 1.0;
        self.rows += 1;
        self.weighted += usize::from(ctx.weights[i] > 0.0);
    }
    fn set(&mut self, other: &Self) {
        self.classes.copy_from_slice(&other.classes);
        self.rows = other.rows;
        self.weighted = other.weighted;
    }
    fn plus(&mut self, other: &Self) {
        for (a, b) in self.classes.iter_mut().zip(&other.classes) {
            *a += b;
        }
        self.rows += other.rows;
        self.weighted += other.weighted;
    }
    /// Removes the counts of `other`, a subset of these rows.
    fn minus(&mut self, other: &Self) {
        for (a, b) in self.classes.iter_mut().zip(&other.classes) {
            *a -= b;
        }
        self.rows -= other.rows;
        self.weighted -= other.weighted;
    }
    fn admissible(&self, ctx: &Context<'_>) -> bool {
        self.rows >= ctx.options.min_samples_leaf && self.weighted > 0
    }
    /// The leaf impurity, as `ctx.impurity` of the fitted classification leaf.
    fn gini(&self, ctx: &Context<'_>, scratch: &mut Vec<f64>) -> f64 {
        scratch.clone_from(&self.classes);
        ctx.class_probabilities(scratch);
        ctx.gini(scratch, self.rows)
    }
}
/// Scores the candidate splits of one feature for the classification
/// lookahead. Numeric cuts without missing codes sweep the rows sorted once;
/// other splits count their partition directly. Counts are exact integers,
/// so the scores equal those of leaves fitted to the partitioned rows.
struct ClassSweep<'a> {
    ctx: &'a Context<'a>,
    ids: &'a [usize],
    total: ClassCounts,
    missing: ClassCounts,
    sorted: Vec<(f64, usize)>,
    next: usize,
    below: ClassCounts,
    threshold: f64,
    left: ClassCounts,
    right: ClassCounts,
    scratch: Vec<f64>,
    /// For a categorical feature: the node's labels, each row's label index
    /// (`usize::MAX` if missing), and the side of each label for a split.
    labels: Vec<String>,
    label_of: Vec<usize>,
    sides: Vec<bool>,
}
impl<'a> ClassSweep<'a> {
    /// `presorted` optionally holds the rows with a number for `j`, sorted.
    fn new(
        ctx: &'a Context<'a>,
        ids: &'a [usize],
        j: usize,
        presorted: Option<Vec<(f64, usize)>>,
    ) -> Self {
        let mut total = ClassCounts::new(ctx);
        let mut missing = ClassCounts::new(ctx);
        let mut sorted = vec![];
        let mut labels = vec![];
        let mut label_of = vec![];
        let categorical = matches!(ctx.data.schema[j].feature_type, FeatureType::Categorical);
        let mut index = BTreeMap::new();
        for &i in ids {
            total.add(ctx, i);
            let v = &ctx.data.rows[i][j];
            if categorical {
                label_of.push(v.label_str().map_or(usize::MAX, |s| {
                    *index.entry(s).or_insert_with_key(|s| {
                        labels.push(s.to_string());
                        labels.len() - 1
                    })
                }));
                continue;
            }
            match v.number() {
                // NaN never goes left of a numeric cut, like a value above it.
                Some(x) if !x.is_nan() => {
                    if presorted.is_none() {
                        sorted.push((x, i));
                    }
                }
                Some(_) => {}
                None => missing.add(ctx, i),
            }
        }
        match presorted {
            Some(presorted) => sorted = presorted,
            None => sorted.sort_by(|a, b| a.0.total_cmp(&b.0)),
        }
        Self {
            labels,
            label_of,
            sides: vec![],
            ctx,
            ids,
            below: ClassCounts::new(ctx),
            left: ClassCounts::new(ctx),
            right: ClassCounts::new(ctx),
            total,
            missing,
            sorted,
            next: 0,
            threshold: f64::NEG_INFINITY,
            scratch: vec![],
        }
    }
    /// The summed child impurity of `split`, if both children are admissible.
    fn score(&mut self, split: &Split) -> Option<f64> {
        let ctx = self.ctx;
        match split {
            Split::Numeric {
                threshold,
                missing_left,
                missing_codes: None,
                ..
            } => {
                // Candidates come in increasing threshold order; restart otherwise.
                if threshold.is_nan() || *threshold < self.threshold {
                    self.below.clear();
                    self.next = 0;
                }
                self.threshold = *threshold;
                while let Some(&(x, i)) = self.sorted.get(self.next)
                    && x <= *threshold
                {
                    self.below.add(ctx, i);
                    self.next += 1;
                }
                self.left.set(&self.below);
                if *missing_left {
                    self.left.plus(&self.missing);
                }
            }
            Split::Categorical {
                left_categories,
                known_categories,
                unknown_left,
                ..
            } if !self.label_of.is_empty() => {
                // Decide each label once, as `goes_left` does for its rows;
                // missing rows still follow the split's missing route.
                self.sides.clear();
                self.sides.extend(self.labels.iter().map(|s| {
                    if !known_categories.contains(s) {
                        *unknown_left
                    } else {
                        left_categories.contains(s)
                    }
                }));
                self.left.clear();
                for (&i, &label) in self.ids.iter().zip(&self.label_of) {
                    let left = match self.sides.get(label) {
                        Some(&side) => side,
                        None => split.goes_left(&ctx.data.rows[i]),
                    };
                    if left {
                        self.left.add(ctx, i);
                    }
                }
            }
            _ => {
                self.left.clear();
                for &i in self.ids {
                    if split.goes_left(&ctx.data.rows[i]) {
                        self.left.add(ctx, i);
                    }
                }
            }
        }
        self.right.set(&self.total);
        self.right.minus(&self.left);
        (self.left.admissible(ctx) && self.right.admissible(ctx)).then(|| {
            self.left.gini(ctx, &mut self.scratch) + self.right.gini(ctx, &mut self.scratch)
        })
    }
}
fn reduce<T: Clone>(v: Vec<T>, max: usize) -> Vec<T> {
    if max == 0 || v.len() <= max {
        v
    } else {
        (0..max)
            .map(|k| v[k * (v.len() - 1) / (max - 1)].clone())
            .collect()
    }
}
/// Missing-value routes for a split on feature `j`: all missing right, all
/// missing left and, for a flagged feature, each nonempty subset of the
/// node's missing codes going left. Unlike GUIDE 46.3, which never sends all
/// flagged missing values right, the empty subset stays a candidate.
fn missing_routes(ctx: &Context<'_>, ids: &[usize], j: usize) -> Vec<(bool, Option<MissingCodes>)> {
    let missing: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| ctx.data.rows[i][j].is_missing())
        .collect();
    if missing.is_empty() {
        return vec![(false, None)];
    }
    let Some(flag) = ctx.flags[j] else {
        return vec![(false, None), (true, None)];
    };
    let mut routes = vec![(false, None)];
    {
        let codes: std::collections::BTreeSet<&str> = missing
            .iter()
            .filter_map(|&i| missing_code(&ctx.data.rows[i], Some(flag)))
            .collect();
        let codes: Vec<&str> = codes.into_iter().collect();
        // GUIDE writes "or NA" only when the node's codes are every code the
        // data file records for this feature's missing values; otherwise it
        // names the codes, and unseen or uncoded values go right.
        let mut universe = std::collections::BTreeSet::new();
        let mut uncoded = false;
        for row in ctx.data.rows.iter().filter(|r| r[j].is_missing()) {
            match missing_code(row, Some(flag)) {
                Some(code) => {
                    universe.insert(code);
                }
                None => uncoded = true,
            }
        }
        let complete = !uncoded && universe.len() == codes.len();
        let all = (1usize << codes.len()) - 1;
        for mask in 1..=all {
            if mask == all && complete {
                continue; // identical to sending every missing value left
            }
            let left = codes
                .iter()
                .enumerate()
                .filter(|(b, _)| mask & (1 << b) != 0)
                .map(|(_, c)| (*c).to_owned())
                .collect();
            routes.push((false, Some(MissingCodes { flag, left })));
        }
    }
    // Last, so that cut splits prefer named codes on equal loss, as in GUIDE.
    routes.push((true, None));
    routes
}
/// Multiclass categorical splits search every subset up to this many levels.
const MAX_EXHAUSTIVE_LEVELS: usize = 11;
/// Candidate left sets for a multiclass categorical split with many levels
/// (Loh 2009, Procedure A.1, step 3). Each level's 0-1 dummy vector is
/// projected on the leading discriminant coordinates, which for one
/// categorical variable are the correspondence-analysis scores of the
/// class-by-level table. GUIDE 46.2/46.3 search cuts on the first two
/// coordinates; tied scores stay on the same side. Without a flag, missing
/// values are scored as one more level, so each set also fixes their route.
fn discriminant_sets(
    ctx: &Context<'_>,
    ids: &[usize],
    j: usize,
    known: &[String],
) -> Vec<(Vec<String>, Option<bool>)> {
    let missing = ctx.flags[j].is_none() && ids.iter().any(|&i| ctx.data.rows[i][j].is_missing());
    let levels = known.len() + usize::from(missing);
    let mut present: Vec<usize> = ids.iter().map(|&i| ctx.y[i] as usize).collect();
    present.sort_unstable();
    present.dedup();
    let mut counts = vec![vec![0.0; levels]; present.len()];
    for &i in ids {
        let level = match ctx.data.rows[i][j].label() {
            Some(level) => known.binary_search(&level).ok(),
            None => missing.then_some(known.len()),
        };
        if let Some(a) = level
            && let Ok(c) = present.binary_search(&(ctx.y[i] as usize))
        {
            counts[c][a] += 1.0;
        }
    }
    let rows: Vec<f64> = counts.iter().map(|r| r.iter().sum()).collect();
    let columns: Vec<f64> = (0..levels)
        .map(|a| counts.iter().map(|r| r[a]).sum())
        .collect();
    let total: f64 = rows.iter().sum();
    if present.len() < 2 || rows.contains(&0.0) || columns.contains(&0.0) {
        return vec![];
    }
    let m: Vec<Vec<f64>> = (0..present.len())
        .map(|p| {
            (0..present.len())
                .map(|q| {
                    (0..levels)
                        .map(|a| counts[p][a] * counts[q][a] / columns[a])
                        .sum::<f64>()
                        / (rows[p] * rows[q]).sqrt()
                })
                .collect()
        })
        .collect();
    let (_, vectors) = stats::symmetric_eigen(&m);
    // Drop the trivial direction (eigenvalue 1, proportional to the square
    // roots of the class counts) by alignment rather than by position.
    let alignment = |v: &[f64]| -> f64 {
        v.iter()
            .zip(&rows)
            .map(|(x, r)| x * (r / total).sqrt())
            .sum::<f64>()
            .abs()
    };
    let trivial = (0..vectors.len())
        .max_by(|&a, &b| alignment(&vectors[a]).total_cmp(&alignment(&vectors[b])))
        .unwrap_or(0);
    let mut sets: Vec<(Vec<String>, Option<bool>)> = vec![];
    for v in (0..vectors.len())
        .filter(|&k| k != trivial)
        .take(2)
        .map(|k| &vectors[k])
    {
        let x: Vec<f64> = v.iter().zip(&rows).map(|(e, r)| e / r.sqrt()).collect();
        let score: Vec<f64> = (0..levels)
            .map(|a| (0..x.len()).map(|p| counts[p][a] * x[p]).sum::<f64>() / columns[a])
            .collect();
        let mut order: Vec<usize> = (0..levels).collect();
        order.sort_by(|&a, &b| score[a].total_cmp(&score[b]).then(a.cmp(&b)));
        for cut in 1..order.len() {
            if stats::less_or_close(score[order[cut]], score[order[cut - 1]]) {
                continue;
            }
            let mut left: Vec<String> = order[..cut]
                .iter()
                .filter_map(|&a| known.get(a).cloned())
                .collect();
            left.sort();
            let set = (left, missing.then(|| order[..cut].contains(&known.len())));
            if !sets.contains(&set) {
                sets.push(set);
            }
        }
    }
    sets
}
/// The left sets GUIDE considers for categorical feature `j` in constant
/// quantile, two-quantile and Poisson trees and in polynomial trees past the
/// exhaustive limit, which treat missing values as a level. None for other
/// trees and for features with a missing-value flag.
fn guide_level_sets(
    ctx: &Context<'_>,
    ids: &[usize],
    j: usize,
) -> Option<Vec<(Vec<String>, Option<bool>)>> {
    let constant = ctx.options.node_model == NodeModel::Constant
        && matches!(
            ctx.loss,
            Loss::Quantile { .. } | Loss::DualQuantile { .. } | Loss::Poisson
        );
    let polynomial = matches!(ctx.options.node_model, NodeModel::Polynomial { .. })
        && ctx.loss == Loss::SquaredError;
    if !(constant || polynomial) || ctx.flags[j].is_some() {
        return None;
    }
    let levels = &ctx.category_levels[j];
    // The node's rows in each of the file's levels, indexed as GUIDE does.
    let mut rows = vec![vec![]; levels.len()];
    for &i in ids {
        let label = ctx.data.rows[i][j].label();
        if let Ok(l) = levels.binary_search_by(|level| category_level_order(level, &label)) {
            rows[l].push(i);
        }
    }
    let set = |order: &[usize]| {
        let mut left: Vec<String> = order.iter().filter_map(|&l| levels[l].clone()).collect();
        left.sort();
        let missing = ids.iter().any(|&i| ctx.data.rows[i][j].is_missing());
        (
            left,
            missing.then(|| order.iter().any(|&l| levels[l].is_none())),
        )
    };
    if polynomial {
        // GUIDE cuts the levels on discriminant coordinates of the signs of the
        // node's residuals. Two classes give one real coordinate, the levels'
        // share of positive residuals; the second, a null direction of its
        // eigenproblem, is not reproduced.
        let model = ctx.fit_child(ids);
        let share = |r: &[usize]| {
            let positive = r
                .iter()
                .filter(|&&i| {
                    ctx.y[i]
                        > model.fitting_scalar(&ctx.data.rows[i], ctx.data.offset(i), &ctx.loss)
                })
                .map(|&i| ctx.weights[i])
                .sum::<f64>();
            positive / r.iter().map(|&i| ctx.weights[i]).sum::<f64>()
        };
        let mut order: Vec<usize> = (0..levels.len()).filter(|&l| !rows[l].is_empty()).collect();
        let shares: Vec<f64> = rows
            .iter()
            .map(|r| if r.is_empty() { 0.0 } else { share(r) })
            .collect();
        order.sort_by(|&a, &b| shares[a].total_cmp(&shares[b]));
        return Some((1..order.len()).map(|cut| set(&order[..cut])).collect());
    }
    // The node's levels sorted by `keys`. Levels absent from the node stay in the
    // sort, which is not stable, so they affect how tied levels end up ordered.
    let sorted = |mut keys: Vec<f64>| {
        let mut order: Vec<usize> = (0..levels.len()).collect();
        crate::discriminant::slatec_sort(&mut keys, &mut order);
        order.retain(|&l| !rows[l].is_empty());
        order
    };
    match ctx.loss {
        Loss::Quantile { probability } => {
            // One cut of the levels sorted by their weighted quantiles: the one
            // with the least weighted loss, unlike numeric cuts, whose loss
            // counts each row once.
            let order = sorted(
                rows.iter()
                    .map(|r: &Vec<usize>| {
                        if r.is_empty() {
                            -f64::MAX
                        } else {
                            let values: Vec<(f64, f64)> =
                                r.iter().map(|&i| (ctx.y[i], ctx.weights[i])).collect();
                            stats::weighted_quantile(&values, probability)
                        }
                    })
                    .collect(),
            );
            let side_loss = |side: &[usize]| {
                let values: Vec<(f64, f64)> = side
                    .iter()
                    .flat_map(|&l| rows[l].iter())
                    .map(|&i| (ctx.y[i], ctx.weights[i]))
                    .collect();
                let q = stats::weighted_quantile(&values, probability);
                values
                    .iter()
                    .map(|&(y, w)| w * crate::node::observation_loss(&ctx.loss, y, q))
                    .sum::<f64>()
            };
            let size = |side: &[usize]| side.iter().map(|&l| rows[l].len()).sum::<usize>();
            let mut best: Option<(f64, usize)> = None;
            for cut in 1..order.len() {
                let (left, right) = order.split_at(cut);
                if size(left) < ctx.options.min_samples_leaf
                    || size(right) < ctx.options.min_samples_leaf
                {
                    continue;
                }
                let loss = side_loss(left) + side_loss(right);
                if best.is_none_or(|(b, _)| loss < b) {
                    best = Some((loss, cut));
                }
            }
            Some(best.map_or(vec![], |(_, cut)| vec![set(&order[..cut])]))
        }
        Loss::Poisson => {
            // Every cut of the levels sorted by mean count, even with an exposure.
            let order = sorted(
                rows.iter()
                    .map(|r: &Vec<usize>| {
                        if r.is_empty() {
                            f64::MAX
                        } else {
                            let count: f64 = r.iter().map(|&i| ctx.y[i] * ctx.weights[i]).sum();
                            count / r.iter().map(|&i| ctx.weights[i]).sum::<f64>()
                        }
                    })
                    .collect(),
            );
            Some((1..order.len()).map(|cut| set(&order[..cut])).collect())
        }
        Loss::DualQuantile { lower, upper } => {
            // One cut: the levels sorted by their weighted share of the lowest
            // class, cut where the two-class Gini of that class against the
            // rest is smallest, the last such cut when several tie.
            let class = crate::selection::dual_quantile_class(ctx, ids, lower, upper);
            let weights = |r: &[usize]| -> (f64, f64) {
                r.iter().fold((0.0, 0.0), |(a, b), &i| {
                    if class(ctx.y[i]) == 0 {
                        (a + ctx.weights[i], b)
                    } else {
                        (a, b + ctx.weights[i])
                    }
                })
            };
            let table: Vec<(f64, f64)> = rows.iter().map(|r| weights(r)).collect();
            let share = |l: usize| table[l].0 / (table[l].0 + table[l].1);
            let mut order: Vec<usize> =
                (0..levels.len()).filter(|&l| !rows[l].is_empty()).collect();
            order.sort_by(|&a, &b| share(a).total_cmp(&share(b)));
            let gini = |a: f64, b: f64| if a + b > 0.0 { a * b / (a + b) } else { 0.0 };
            let total = table.iter().fold((0.0, 0.0), |t, x| (t.0 + x.0, t.1 + x.1));
            let (mut left, mut count_left) = ((0.0, 0.0), 0);
            let mut best: Option<(f64, usize)> = None;
            for cut in 1..order.len() {
                let l = order[cut - 1];
                left = (left.0 + table[l].0, left.1 + table[l].1);
                count_left += rows[l].len();
                if count_left < ctx.options.min_samples_leaf
                    || ids.len() - count_left < ctx.options.min_samples_leaf
                {
                    continue;
                }
                let loss = gini(left.0, left.1) + gini(total.0 - left.0, total.1 - left.1);
                if best.is_none_or(|(b, _)| loss <= b) {
                    best = Some((loss, cut));
                }
            }
            Some(best.map_or(vec![], |(_, cut)| vec![set(&order[..cut])]))
        }
        _ => None,
    }
}
/// GUIDE 46.2/46.3 put the side with fewer categories on the left, counting
/// missing values as one category, or each flag code and uncoded missing
/// values separately; ties keep the given orientation. Unseen levels and
/// uncoded missing values always go right, so a split needing them on the
/// left keeps its orientation.
fn orient_fewer_left(split: Split, node_missing: &[&[Value]]) -> Split {
    let Split::Categorical {
        feature,
        left_categories,
        known_categories,
        missing_left,
        unknown_left,
        missing_codes,
    } = split
    else {
        return split;
    };
    let flag = missing_codes.as_ref().map(|c| c.flag);
    let codes: std::collections::BTreeSet<&str> = node_missing
        .iter()
        .filter_map(|row| missing_code(row, flag))
        .collect();
    let uncoded = node_missing
        .iter()
        .any(|row| missing_code(row, flag).is_none());
    let (left_missing, right_missing) = match &missing_codes {
        Some(c) => (
            c.left.len(),
            codes.len() - c.left.len() + usize::from(uncoded),
        ),
        None if node_missing.is_empty() => (0, 0),
        None => (usize::from(missing_left), usize::from(!missing_left)),
    };
    let left = left_categories.len() + left_missing;
    let right = known_categories.len() - left_categories.len() + right_missing;
    if left <= right || (missing_codes.is_some() && uncoded) {
        return Split::Categorical {
            feature,
            left_categories,
            known_categories,
            missing_left,
            unknown_left,
            missing_codes,
        };
    }
    let flipped_codes = missing_codes.and_then(|c| {
        let left: Vec<String> = codes
            .iter()
            .filter(|code| !c.left.iter().any(|l| l == *code))
            .map(|code| (*code).to_owned())
            .collect();
        (!left.is_empty()).then_some(MissingCodes { flag: c.flag, left })
    });
    Split::Categorical {
        feature,
        left_categories: known_categories
            .iter()
            .filter(|c| !left_categories.contains(c))
            .cloned()
            .collect(),
        known_categories,
        // Without missing values in the node the route is a default, kept right.
        missing_left: !node_missing.is_empty() && flag.is_none() && !missing_left,
        unknown_left,
        missing_codes: flipped_codes,
    }
}
pub(crate) fn candidates(ctx: &Context<'_>, ids: &[usize], j: usize) -> Vec<Split> {
    candidates_sorted(ctx, ids, j, None, false)
}
/// `candidates`, given the rows' numeric values of feature `j` in
/// `f64::total_cmp` order when they are already sorted. `grid` forces GUIDE's
/// fixed grid of numerical cuts.
fn candidates_sorted(
    ctx: &Context<'_>,
    ids: &[usize],
    j: usize,
    sorted: Option<&[(f64, usize)]>,
    grid: bool,
) -> Vec<Split> {
    let mut result = vec![];
    let routes = missing_routes(ctx, ids, j);
    if routes.len() > 1 && ids.iter().any(|&i| !ctx.data.rows[i][j].is_missing()) {
        // Missing-only splits try "all missing left" before named codes,
        // so equal-loss ties choose it, as in GUIDE.
        result.push(Split::Missing {
            feature: j,
            missing_codes: None,
        });
        for (_, missing_codes) in routes.iter().filter(|(_, c)| c.is_some()) {
            result.push(Split::Missing {
                feature: j,
                missing_codes: missing_codes.clone(),
            });
        }
    }
    let directions: Vec<bool> = routes
        .iter()
        .filter(|(_, codes)| codes.is_none())
        .map(|(left, _)| *left)
        .collect();
    match ctx.data.schema[j].feature_type {
        FeatureType::Numeric => {
            let values = if let Some(sorted) = sorted {
                sorted.iter().map(|&(x, _)| x).collect()
            } else {
                let mut values: Vec<f64> = ids
                    .iter()
                    .filter_map(|&i| ctx.data.rows[i][j].number())
                    .collect();
                values.sort_by(f64::total_cmp);
                values
            };
            let mut values = values;
            // Native numerical rank bounds apply before routing missing rows:
            // left >= minimum observed values, right > minimum at the root and
            // on GUIDE's fixed cut grid, right >= minimum in other nodes. Both
            // endpoints are confirmed by forward/reversed boundary probes.
            // Keep missingness-only splits as a separate candidate above.
            let minimum = ctx.options.min_samples_leaf;
            let root = ids.len() == ctx.root_samples;
            let exclusive = usize::from(
                root || grid
                    || native_cut_grid(ctx)
                    || ctx.options.node_model != NodeModel::Constant,
            );
            let scan = native_cut_grid(ctx);
            let missing = ids.len() - values.len();
            // With missing numeric values in the file, GUIDE's scan bounds the
            // sides as routed: missing rows count on the left, and a right side
            // of exactly the minimum is allowed.
            let routed_bounds = scan && ctx.missing_numeric;
            if minimum == 0
                || values.is_empty()
                || (!routed_bounds && values.len() <= minimum + minimum)
            {
                return result;
            }
            let (lower, upper) = if routed_bounds {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else {
                (
                    values[minimum - 1],
                    values[values.len() - minimum - exclusive],
                )
            };
            let midpoint = |a: f64, b: f64| {
                let mid = a / 2.0 + b / 2.0;
                if mid >= b { a } else { mid }
            };
            let cuts: Vec<f64> = if scan {
                native_cut_scan(&values, missing, minimum, ctx.missing_numeric)
                    .into_iter()
                    .filter(|&k| {
                        k >= 1
                            && (!routed_bounds
                                || (missing + k >= minimum && values.len() - k >= minimum))
                    })
                    .map(|k| midpoint(values[k - 1], values[k]))
                    .collect()
            } else if grid {
                // Parent cuts of interaction pairs: s - 1 + floor(j (m - 1) / 101)
                // rows on the left, with s the minimum node size and m = n - 2s + 1.
                let n = values.len();
                let m = (n + 1).saturating_sub(2 * minimum);
                let positions: Vec<usize> = if m <= NATIVE_CUT_GRID {
                    (1..n).collect()
                } else {
                    (0..NATIVE_CUT_GRID)
                        .map(|k| minimum - 1 + k * (m - 1) / (NATIVE_CUT_GRID - 1))
                        .collect()
                };
                let mut cuts: Vec<f64> = positions
                    .into_iter()
                    .filter(|&k| k >= 1 && k < n && values[k - 1] < values[k])
                    .map(|k| midpoint(values[k - 1], values[k]))
                    .collect();
                cuts.dedup();
                cuts
            } else {
                values.dedup();
                reduce(
                    values.windows(2).map(|p| midpoint(p[0], p[1])).collect(),
                    ctx.options.max_split_candidates,
                )
            };
            for threshold in cuts {
                if threshold < lower || threshold >= upper {
                    continue;
                }
                for (missing_left, missing_codes) in &routes {
                    // Quantile and Poisson trees keep missing rows left, where
                    // GUIDE's scan sorts them; polynomial least squares chooses.
                    if !*missing_left
                        && missing_codes.is_none()
                        && missing > 0
                        && matches!(
                            ctx.loss,
                            Loss::Poisson | Loss::Quantile { .. } | Loss::DualQuantile { .. }
                        )
                    {
                        continue;
                    }
                    result.push(Split::Numeric {
                        feature: j,
                        threshold,
                        missing_left: *missing_left,
                        missing_codes: missing_codes.clone(),
                    });
                }
            }
        }
        FeatureType::Periodic { period } => {
            let mut values: Vec<f64> = ids
                .iter()
                .filter_map(|&i| ctx.data.rows[i][j].number())
                .map(|x| x.rem_euclid(period))
                .collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            if values.len() > 1 {
                let mut cuts: Vec<f64> = values.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect();
                cuts.push(
                    ((values[0] + values[values.len() - 1] + period) / 2.0).rem_euclid(period),
                );
                cuts.sort_by(f64::total_cmp);
                let cuts = reduce(cuts, ctx.options.max_split_candidates);
                for a in 0..cuts.len() {
                    for b in a + 1..cuts.len() {
                        for &missing_left in &directions {
                            result.push(Split::Periodic {
                                feature: j,
                                start: cuts[a],
                                end: cuts[b],
                                period,
                                missing_left,
                            });
                        }
                    }
                }
            }
        }
        FeatureType::Categorical => {
            let mut groups: BTreeMap<String, (f64, f64)> = BTreeMap::new();
            let exposure_scale = if matches!(ctx.loss, Loss::Poisson) {
                ids.iter().map(|&i| ctx.data.offset(i)).fold(0.0, f64::max)
            } else {
                1.0
            };
            for &i in ids {
                if let Some(s) = ctx.data.rows[i][j].label() {
                    let e = groups.entry(s).or_default();
                    e.0 += ctx.y[i] * ctx.weights[i];
                    e.1 += ctx.weights[i]
                        * if matches!(ctx.loss, Loss::Poisson) {
                            ctx.data.offset(i) / exposure_scale
                        } else {
                            1.0
                        };
                }
            }
            let known: Vec<String> = groups.keys().cloned().collect();
            let k = known.len();
            // Mean ordering is sufficient for constant SSE leaves, but can
            // omit the optimum when child regression slopes differ. GUIDE
            // searches every subset through 11 levels.
            let exhaustive_linear = matches!(
                ctx.options.node_model,
                NodeModel::Linear | NodeModel::Polynomial { .. }
            ) && ctx.loss == Loss::SquaredError
                && k <= MAX_EXHAUSTIVE_LEVELS;
            if exhaustive_linear {
                // Native orientation fixes the first locally observed level
                // on the left. Include missingness as the lexical token NA;
                // excluded global levels cannot anchor a local split.
                let levels =
                    sorted_category_levels(ids.iter().map(|&i| ctx.data.rows[i][j].label()));
                if levels.len() < 2 {
                    return result;
                }
                // Replace the generic missing-only candidate as well, so its
                // orientation and unknown-level route use the same convention.
                result.clear();
                for mask in 0..(1usize << (levels.len() - 1)) - 1 {
                    let left: Vec<_> = levels
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i == 0 || mask & (1 << (i - 1)) != 0)
                        .map(|(_, level)| level)
                        .collect();
                    let split = Split::Categorical {
                        feature: j,
                        left_categories: left.iter().filter_map(|level| (*level).clone()).collect(),
                        known_categories: known.clone(),
                        missing_left: left.iter().any(|level| level.is_none()),
                        unknown_left: false,
                        missing_codes: None,
                    };
                    result.push(if ctx.options.node_model == NodeModel::Linear {
                        split
                    } else {
                        let node_missing: Vec<&[Value]> = ids
                            .iter()
                            .map(|&i| ctx.data.rows[i].as_slice())
                            .filter(|row| row[j].is_missing())
                            .collect();
                        orient_fewer_left(split, &node_missing)
                    });
                }
                return result;
            }
            if k < 2 {
                return result;
            }
            // Each set may fix the missing route (discriminant and quantile
            // searches score missing values as a level); otherwise every route
            // is tried.
            let sets: Vec<(Vec<String>, Option<bool>)> =
                if let Some(sets) = guide_level_sets(ctx, ids, j) {
                    // Only these sets: a split of missing values alone is a
                    // candidate only when it is one of them.
                    result.clear();
                    sets
                } else if ctx.classes.len() > 2 && k > MAX_EXHAUSTIVE_LEVELS {
                    discriminant_sets(ctx, ids, j, &known)
                } else if ctx.classes.len() > 2 {
                    (1..(1usize << (k - 1)))
                        .map(|mask| {
                            let set = known
                                .iter()
                                .take(k - 1)
                                .enumerate()
                                .filter(|(i, _)| mask & (1 << i) != 0)
                                .map(|(_, s)| s.clone())
                                .collect();
                            (set, None)
                        })
                        .collect()
                } else {
                    let mut order = known.clone();
                    order.sort_by(|a, b| {
                        let x = groups[a];
                        let y = groups[b];
                        let order = (x.0 / x.1).total_cmp(&(y.0 / y.1));
                        // Binary classification puts the higher class proportion
                        // on the left; regression orders by increasing response.
                        (if ctx.classifying() {
                            order.reverse()
                        } else {
                            order
                        })
                        .then(a.cmp(b))
                    });
                    reduce(
                        (1..k).map(|n| (order[..n].to_vec(), None)).collect(),
                        ctx.options.max_split_candidates,
                    )
                };
            // Prefixes of the real-level order crossed with every missing
            // route contain the optimum over levels and codes jointly.
            let node_missing: Vec<&[Value]> = ids
                .iter()
                .map(|&i| ctx.data.rows[i].as_slice())
                .filter(|row| row[j].is_missing())
                .collect();
            // Uncoded missing values always go right, so a partition placing
            // them with a level set needs that set's complement on the left.
            let mut sets = sets;
            if let Some(flag) = ctx.flags[j]
                && node_missing
                    .iter()
                    .any(|row| missing_code(row, Some(flag)).is_none())
            {
                let complements: Vec<(Vec<String>, Option<bool>)> = sets
                    .iter()
                    .map(|(set, fixed)| {
                        let complement =
                            known.iter().filter(|c| !set.contains(c)).cloned().collect();
                        (complement, *fixed)
                    })
                    .collect();
                sets.extend(complements);
            }
            for (left_categories, fixed) in sets {
                for (missing_left, missing_codes) in routes
                    .iter()
                    .filter(|(left, codes)| fixed.is_none_or(|f| codes.is_none() && *left == f))
                {
                    result.push(orient_fewer_left(
                        Split::Categorical {
                            feature: j,
                            left_categories: left_categories.clone(),
                            known_categories: known.clone(),
                            missing_left: *missing_left,
                            unknown_left: false,
                            missing_codes: missing_codes.clone(),
                        },
                        &node_missing,
                    ));
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Positions below come from native GUIDE 46.3 step-response probes: one run
    /// per possible step, recording the left row count of the root cut.
    #[test]
    fn cut_scan_reaches_the_positions_guide_reaches() {
        let unique = |n: usize| (1..=n).map(|i| i as f64).collect::<Vec<f64>>();
        let ends = |cuts: Vec<usize>, first: &[usize], last: &[usize]| {
            assert_eq!(&cuts[..first.len()], first);
            assert_eq!(&cuts[cuts.len() - last.len()..], last);
        };
        // Unique values: the span is n - 2s, or n - s with a missing value in the file.
        ends(
            native_cut_scan(&unique(872), 0, 2, false),
            &[9, 18, 26],
            &[843, 851, 860],
        );
        ends(
            native_cut_scan(&unique(872), 0, 2, true),
            &[9, 18, 26],
            &[845, 853, 862],
        );
        ends(
            native_cut_scan(&unique(872), 0, 10, true),
            &[17, 26, 34],
            &[845, 853, 862],
        );
        ends(
            native_cut_scan(&unique(1615), 0, 5, false),
            &[19, 35, 51],
            &[1577, 1593],
        );
        // A position inside a tie takes the last boundary before it.
        let runs: Vec<f64> = (0..2000).map(|i| (1 + i * 150 / 2000) as f64).collect();
        ends(
            native_cut_scan(&runs, 0, 2, false),
            &[14, 40, 54, 80, 94, 107, 134, 147, 174],
            &[1907, 1934, 1947, 1974],
        );
        // Top half tied: the last boundary is still reached.
        let top: Vec<f64> = (1..=1000)
            .map(f64::from)
            .chain(std::iter::repeat_n(5000.0, 1000))
            .collect();
        ends(
            native_cut_scan(&top, 0, 2, false),
            &[20, 40, 60, 80, 99, 119, 139, 159, 178],
            &[949, 969, 989, 1000],
        );
        ends(
            native_cut_scan(&top, 0, 2, true),
            &[20, 40, 60, 80],
            &[950, 970, 990, 1000],
        );
        // Bottom half tied: consecutive cuts follow the block until the scan catches up.
        let bottom: Vec<f64> = std::iter::repeat_n(0.0, 1000)
            .chain((1..=1000).map(f64::from))
            .collect();
        ends(
            native_cut_scan(&bottom, 0, 2, false),
            &[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008],
            &[1917, 1937, 1957, 1977],
        );
        // Few distinct values: every boundary is a candidate.
        let few: Vec<f64> = (0..2000).map(|i| (1 + i * 60 / 2000) as f64).collect();
        assert_eq!(native_cut_scan(&few, 0, 2, false).len(), 59);
        // Missing rows sort first, and their block ends at a boundary of its own
        // (count 0): 50 missing, then 5 consecutive cuts, then the grid.
        ends(
            native_cut_scan(&unique(872), 50, 2, true),
            &[0, 1, 2, 3, 4, 5, 14, 23, 32, 42, 51, 60, 69],
            &[843, 852, 861],
        );
    }

    #[test]
    fn class_sweep_matches_partitioned_leaves() {
        let feature = |name: &str, feature_type| FeatureSchema {
            name: name.into(),
            feature_type,
            role: Role::Split,
            flags: None,
        };
        let rows: Vec<Vec<Value>> = (0..60)
            .map(|i| {
                let x = match i % 13 {
                    0 => Value::Missing,
                    7 => Value::Number(f64::NAN),
                    _ => Value::Number(((i * 7) % 11) as f64),
                };
                let c = if i % 9 == 4 {
                    Value::Missing
                } else {
                    Value::Text(["a", "b", "c", "d"][(i * 5) % 4].into())
                };
                vec![x, c]
            })
            .collect();
        let data = Dataset {
            schema: vec![
                feature("x", FeatureType::Numeric),
                feature("c", FeatureType::Categorical),
            ],
            targets: (0..60)
                .map(|i| Value::Text(["p", "q", "r"][(i * 3 + i / 7) % 3].into()))
                .collect(),
            weights: (0..60)
                .map(|i| if i % 6 == 0 { 0.0 } else { 1.0 })
                .collect(),
            offsets: vec![],
            rows,
        };
        let options = FitOptions {
            task: Task::Classification,
            ..Default::default()
        };
        let all: Vec<usize> = (0..60).collect();
        let ctx = Context::new(&data, &options, &all, None).unwrap();
        let (mut l, mut r, mut scored) = (vec![], vec![], 0);
        for ids in [
            all.clone(),
            all.iter().copied().filter(|i| i % 4 != 1).collect(),
        ] {
            for j in 0..2 {
                let mut splits = candidates(&ctx, &ids, j);
                assert!(splits.len() > 3);
                // Out-of-order thresholds restart the sweep.
                splits.extend(candidates(&ctx, &ids, j).into_iter().rev());
                let mut sweep = ClassSweep::new(&ctx, &ids, j, None);
                // Presorted rows, in any order among equal values, give the
                // same candidates and scores.
                let mut presorted: Vec<(f64, usize)> = ids
                    .iter()
                    .rev()
                    .filter_map(|&i| data.rows[i][j].number().map(|x| (x, i)))
                    .collect();
                presorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                if j == 0 {
                    assert_eq!(
                        format!(
                            "{:?}",
                            candidates_sorted(&ctx, &ids, j, Some(&presorted), false)
                        ),
                        format!("{:?}", candidates(&ctx, &ids, j))
                    );
                }
                presorted.retain(|p| !p.0.is_nan());
                let mut presorted_sweep =
                    ClassSweep::new(&ctx, &ids, j, (j == 0).then_some(presorted));
                for s in &splits {
                    partition(&ids, s, &data, &mut l, &mut r);
                    let expected = admissible(&ctx, &l, &r).then(|| {
                        ctx.impurity(&ctx.fit_leaf(&l), &l) + ctx.impurity(&ctx.fit_leaf(&r), &r)
                    });
                    assert_eq!(sweep.score(s), expected);
                    assert_eq!(presorted_sweep.score(s), expected);
                    scored += usize::from(expected.is_some());
                }
            }
        }
        assert!(scored > 40);
    }

    #[test]
    fn regression_contenders_keep_the_exact_scan_result() {
        let x = |i: usize, j: usize| ((i * (7 + 6 * j) + j * 13) % 97) as f64;
        for offset in [0.0, 1e4, 1e9] {
            let rows: Vec<Vec<Value>> = (0..300)
                .map(|i| {
                    let a = if i % 17 == 3 {
                        Value::Missing
                    } else {
                        Value::Number(x(i, 0))
                    };
                    vec![a, Value::Number(x(i, 1))]
                })
                .collect();
            let data = Dataset {
                schema: (0..2)
                    .map(|j| FeatureSchema {
                        name: format!("x{j}"),
                        feature_type: FeatureType::Numeric,
                        role: Role::Split,
                        flags: None,
                    })
                    .collect(),
                targets: (0..300)
                    .map(|i| {
                        let signal = if x(i, 0) < 40.0 { 1.0 } else { 3.0 } + x(i, 1) / 50.0;
                        Value::Number(offset + signal + ((i * 31) % 11) as f64 * 0.05)
                    })
                    .collect(),
                weights: (0..300).map(|i| [1.0, 0.0, 2.0][i % 3]).collect(),
                offsets: vec![],
                rows,
            };
            let options = FitOptions::default();
            let all: Vec<usize> = (0..300).collect();
            let ctx = Context::new(&data, &options, &all, None).unwrap();
            let scale = ctx.impurity(&ctx.fit_leaf(&all), &all);
            let (mut l, mut r) = (vec![], vec![]);
            for ids in [
                all.clone(),
                all.iter().copied().filter(|i| i % 5 != 0).collect(),
            ] {
                let splits: Vec<Split> = (0..2).flat_map(|j| candidates(&ctx, &ids, j)).collect();
                let exact = exact_candidates(&ctx, &ids, &splits, scale).unwrap();
                let scores: Vec<Option<f64>> = splits
                    .iter()
                    .map(|s| {
                        partition(&ids, s, &data, &mut l, &mut r);
                        admissible(&ctx, &l, &r).then(|| {
                            ctx.impurity(&ctx.fit_leaf(&l), &l)
                                + ctx.impurity(&ctx.fit_leaf(&r), &r)
                        })
                    })
                    .collect();
                let scan = |keep: &dyn Fn(usize) -> bool| {
                    let mut best: Option<(usize, f64)> = None;
                    for (k, score) in scores.iter().enumerate() {
                        if let Some(score) = *score
                            && keep(k)
                            && best.is_none_or(|b| stats::strictly_less(score, b.1))
                        {
                            best = Some((k, score));
                        }
                    }
                    best
                };
                assert!(exact.iter().filter(|e| !**e).count() > splits.len() / 2);
                assert_eq!(scan(&|k| exact[k]), scan(&|_| true), "offset {offset}");
            }
        }
    }
}
