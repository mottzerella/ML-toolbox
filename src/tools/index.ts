import type { BaseTool, ToolContext } from './base.js';
import { MCPToolError, ErrorCode } from '../utils/errors.js';

import { LoadDataTool } from './data-prep/load-data.js';
import { GetDataInfoTool } from './data-prep/get-data-info.js';
import { CleanMissingValuesTool } from './data-prep/clean-missing.js';
import { HandleOutliersTool } from './data-prep/handle-outliers.js';
import { TransformColumnsTool } from './data-prep/transform-columns.js';
import { ComputeReturnsTool } from './data-prep/compute-returns.js';
import { ComputeRollingStatsTool } from './data-prep/compute-rolling.js';
import { FilterDataTool } from './data-prep/filter-data.js';

import { SummarizeStatisticsTool } from './eda/summarize-stats.js';
import { ValueCountsTool } from './eda/value-counts.js';
import { ComputeCorrelationMatrixTool } from './eda/correlation-matrix.js';
import { PlotDistributionTool } from './eda/plot-distribution.js';
import { PlotBoxplotTool } from './eda/plot-boxplot.js';
import { PlotScatterTool } from './eda/plot-scatter.js';
import { PlotCorrelationHeatmapTool } from './eda/plot-heatmap.js';
import { PlotTimeSeriesTool } from './eda/plot-timeseries.js';
import { ProfileDatasetTool } from './eda/profile-dataset.js';

import { CorrelationSignificanceTool } from './statistics/correlation-significance.js';
import { TTestTool } from './statistics/t-test.js';
import { AnovaTool } from './statistics/anova.js';
import { ChiSquareTestTool } from './statistics/chi-square.js';
import { ComputeCovarianceTool } from './statistics/covariance.js';
import { FeatureImportanceTool } from './statistics/feature-importance.js';
import { ClusterAnalysisTool } from './statistics/cluster-analysis.js';
import { PCAAnalysisTool } from './statistics/pca-analysis.js';

import { TestStationarityTool } from './timeseries/test-stationarity.js';
import { SeasonalDecomposeTool } from './timeseries/seasonal-decompose.js';
import { PlotACFPACFTool } from './timeseries/plot-acf-pacf.js';
import { FitArimaTool } from './timeseries/fit-arima.js';
import { FitProphetTool } from './timeseries/fit-prophet.js';
import { ComputeVolatilityTool } from './timeseries/compute-volatility.js';
import { ComputeRollingCorrelationTool } from './timeseries/rolling-correlation.js';
import { TestCointegrationTool } from './timeseries/test-cointegration.js';
import { DetectAnomaliesTool } from './timeseries/detect-anomalies.js';
import { DifferenceSeriesTool } from './timeseries/difference-series.js';

import { ListDataFramesTool } from './session/list-dataframes.js';
import { PreviewDataTool } from './session/preview-data.js';
import { DropDataFrameTool } from './session/drop-dataframe.js';
import { ExportDataTool } from './session/export-data.js';

import { ComputePerformanceMetricsTool } from './performance/compute-performance-metrics.js';
import { AnalyzeDistributionTool } from './distribution/analyze-distribution.js';
import { FitGarchModelTool } from './volatility/fit-garch-model.js';
import { ComputeGarchVarTool } from './volatility/compute-garch-var.js';
import { ComputeHurstExponentTool } from './memory/compute-hurst-exponent.js';
import { FitHiddenMarkovModelTool } from './regime/fit-hidden-markov-model.js';
import { FitMarkovSwitchingRegressionTool } from './regime/fit-markov-switching-regression.js';
import { DetectChangePointsTool } from './changepoint/detect-change-points.js';
import { DiscoverCausalGraphTool } from './causality/discover-causal-graph.js';
import { TestGrangerCausalityTool } from './causality/test-granger-causality.js';
import { ComputeNonlinearDependenciesTool } from './nonlinear/compute-nonlinear-dependencies.js';
import { ComputeFactorExposuresTool } from './factor/compute-factor-exposures.js';
import { AnalyzeFactorPerformanceTool } from './factor/analyze-factor-performance.js';
import { CreatePurgedCvSplitsTool } from './cv/create-purged-cv-splits.js';
import { EvaluateModelWithPurgedCvTool } from './cv/evaluate-model-with-purged-cv.js';
import { FitTemporalFusionTransformerTool } from './deep-learning/fit-temporal-fusion-transformer.js';
import { FitNBeatsTool } from './deep-learning/fit-nbeats.js';

export class ToolRegistry {
  private readonly tools: Map<string, BaseTool<unknown, unknown>> = new Map();

  constructor() {
    this.registerDefaultTools();
  }

  private registerDefaultTools(): void {
    // Data Preparation tools
    this.register(new LoadDataTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new GetDataInfoTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new CleanMissingValuesTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new HandleOutliersTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new TransformColumnsTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeReturnsTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeRollingStatsTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new FilterDataTool() as unknown as BaseTool<unknown, unknown>);

    // EDA tools
    this.register(new SummarizeStatisticsTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ValueCountsTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeCorrelationMatrixTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PlotDistributionTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PlotBoxplotTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PlotScatterTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PlotCorrelationHeatmapTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PlotTimeSeriesTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ProfileDatasetTool() as unknown as BaseTool<unknown, unknown>);

    // Statistics tools
    this.register(new CorrelationSignificanceTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new TTestTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new AnovaTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ChiSquareTestTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeCovarianceTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new FeatureImportanceTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ClusterAnalysisTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PCAAnalysisTool() as unknown as BaseTool<unknown, unknown>);

    // Time series tools
    this.register(new TestStationarityTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new SeasonalDecomposeTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PlotACFPACFTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new FitArimaTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new FitProphetTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeVolatilityTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeRollingCorrelationTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new TestCointegrationTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new DetectAnomaliesTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new DifferenceSeriesTool() as unknown as BaseTool<unknown, unknown>);

    // Session tools
    this.register(new ListDataFramesTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new PreviewDataTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new DropDataFrameTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ExportDataTool() as unknown as BaseTool<unknown, unknown>);

    // Performance metrics tools
    this.register(new ComputePerformanceMetricsTool() as unknown as BaseTool<unknown, unknown>);

    // Distribution tools
    this.register(new AnalyzeDistributionTool() as unknown as BaseTool<unknown, unknown>);

    // Volatility modeling tools
    this.register(new FitGarchModelTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new ComputeGarchVarTool() as unknown as BaseTool<unknown, unknown>);

    // Memory analysis tools
    this.register(new ComputeHurstExponentTool() as unknown as BaseTool<unknown, unknown>);

    // Regime detection tools
    this.register(new FitHiddenMarkovModelTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new FitMarkovSwitchingRegressionTool() as unknown as BaseTool<unknown, unknown>);

    // Change-point tools
    this.register(new DetectChangePointsTool() as unknown as BaseTool<unknown, unknown>);

    // Causality tools
    this.register(new DiscoverCausalGraphTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new TestGrangerCausalityTool() as unknown as BaseTool<unknown, unknown>);

    // Non-linear dependency tools
    this.register(new ComputeNonlinearDependenciesTool() as unknown as BaseTool<unknown, unknown>);

    // Factor tools
    this.register(new ComputeFactorExposuresTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new AnalyzeFactorPerformanceTool() as unknown as BaseTool<unknown, unknown>);

    // Cross-validation tools
    this.register(new CreatePurgedCvSplitsTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new EvaluateModelWithPurgedCvTool() as unknown as BaseTool<unknown, unknown>);

    // Deep learning tools (execution gated by ENABLE_DEEP_LEARNING_TOOLS=1)
    this.register(new FitTemporalFusionTransformerTool() as unknown as BaseTool<unknown, unknown>);
    this.register(new FitNBeatsTool() as unknown as BaseTool<unknown, unknown>);
  }

  register(tool: BaseTool<unknown, unknown>): void {
    if (this.tools.has(tool.metadata.name)) {
      throw new Error(`Tool '${tool.metadata.name}' already registered`);
    }
    this.tools.set(tool.metadata.name, tool);
  }

  getTool(name: string): BaseTool<unknown, unknown> {
    const tool = this.tools.get(name);
    if (!tool) {
      throw new MCPToolError(
        ErrorCode.INVALID_PARAMETER,
        `Unknown tool: ${name}`,
        `Available tools: ${Array.from(this.tools.keys()).join(', ')}`
      );
    }
    return tool;
  }

  getAllTools(): BaseTool<unknown, unknown>[] {
    return Array.from(this.tools.values());
  }

  getMCPTools() {
    return this.getAllTools().map((tool) => tool.toMCPTool());
  }

  async executeTool(name: string, params: unknown, context: ToolContext): Promise<unknown> {
    const tool = this.getTool(name);

    // Validate input
    const validatedParams = tool.inputSchema.parse(params);

    // Execute
    const result = await tool.execute(validatedParams as never, context);

    // Validate output (fail-fast)
    tool.outputSchema.parse(result);

    return result;
  }
}

export const toolRegistry = new ToolRegistry();

