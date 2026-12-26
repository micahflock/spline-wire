import type { Problem } from "../core/remarks";

/** The pipeline's message for a person, Python's ValueError: shown as is, under the heading the pages have for its
 * `problem` (Python's MeasureError), if it has one. Anything else thrown from the pipeline is a bug. */
export class PipelineError extends Error {
  override name = "PipelineError";
  constructor(message: string, readonly problem: Problem | null = null) {
    super(message);
  }
}
