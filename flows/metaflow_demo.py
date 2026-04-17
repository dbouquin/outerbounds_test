"""
Metaflow basics demo — run with:

  python $HOME/flows/metaflow_demo.py run

"""
from metaflow import FlowSpec, step, Parameter, current
import datetime
 
 
class BasicFlow(FlowSpec):
    """
    A tour of core Metaflow features:
      1. Parameters     — user-supplied values at run time
      2. Linear steps   — sequential execution with artifact passing
      3. Branching      — fan-out to parallel steps
      4. Joining        — fan-in to collect parallel results
      5. Artifacts      — self.* values saved and inspectable later
    """
 
    # --- Parameters (pass on CLI with --name value) --------------------------
    greeting = Parameter(
        "greeting",
        help="Opening word used in the message artifact",
        default="Hello",
    )
    multiplier = Parameter(
        "multiplier",
        help="Scales the numbers produced in the branch steps",
        default=10,
        type=int,
    )
 
    # --- Steps ---------------------------------------------------------------
 
    @step
    def start(self):
        """Kick off the flow and record a timestamp artifact."""
        self.run_started_at = datetime.datetime.utcnow().isoformat()
        print(f"[start] Flow '{current.flow_name}', run {current.run_id}")
        print(f"[start] Parameters: greeting={self.greeting!r}, multiplier={self.multiplier}")
        self.next(self.process_text, self.process_numbers)  # fan-out
 
    # --- Branch A: text processing -------------------------------------------
 
    @step
    def process_text(self):
        """Demonstrate a simple string artifact."""
        self.message = f"{self.greeting}, from Metaflow!"
        self.word_count = len(self.message.split())
        print(f"[process_text] message={self.message!r}  words={self.word_count}")
        self.next(self.join)
 
    # --- Branch B: numeric processing ----------------------------------------
 
    @step
    def process_numbers(self):
        """Demonstrate a list artifact and basic computation."""
        raw = list(range(1, 6))                         # [1, 2, 3, 4, 5]
        self.numbers = [n * self.multiplier for n in raw]
        self.total = sum(self.numbers)
        print(f"[process_numbers] numbers={self.numbers}  total={self.total}")
        self.next(self.join)
 
    # --- Join -----------------------------------------------------------------
 
    @step
    def join(self, inputs):
        """
        Merge artifacts from both branches.
        `inputs` is a list of the completed branch steps; access their
        artifacts with inputs.<branch_step_name>.<artifact_name>.
        """
        self.message = inputs.process_text.message
        self.word_count = inputs.process_text.word_count
        self.numbers = inputs.process_numbers.numbers
        self.total = inputs.process_numbers.total
        self.run_started_at = inputs.process_text.run_started_at  # forwarded from start
 
        print(f"[join] Merged artifacts from {len(list(inputs))} branches")
        self.next(self.end)
 
    @step
    def end(self):
        """Summarise everything — all self.* values are persisted."""
        print("\n=== Run summary ===")
        print(f"  Flow          : {current.flow_name}")
        print(f"  Run ID        : {current.run_id}")
        print(f"  Started at    : {self.run_started_at}")
        print(f"  Message       : {self.message}")
        print(f"  Word count    : {self.word_count}")
        print(f"  Numbers       : {self.numbers}")
        print(f"  Total         : {self.total}")
        print("===================\n")
        print("Tip: inspect artifacts later with the Metaflow client:")
        print("  from metaflow import Flow")
        print(f"  run = Flow('{current.flow_name}').latest_run")
        print("  print(run['end'].task.data.message)")
 
 
if __name__ == "__main__":
    BasicFlow()