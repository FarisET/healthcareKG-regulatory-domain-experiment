# dependency install: pip install neo4j datetime
import os
from neo4j import GraphDatabase
from datetime import datetime

# --- 1. Neo4j Configuration (replace with your values) ---
NEO4J_URI = "#"  # e.g. "neo4j+s://<instance>.databases.neo4j.io"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "#"

class GoldenPathBuilder:
    """
    Builds a minimal Neo4j graph to demonstrate the 'golden query' path,
    then executes the golden query and prints human-readable results.
    """

    def __init__(self, uri, user, password, database="neo4j"):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            print("✅ Neo4j Connection Successful")
        except Exception as e:
            print(f"❌ Neo4j Connection Failed: {e}")
            self.driver = None

    def close(self):
        if self.driver:
            self.driver.close()
            print("\nNeo4j connection closed.")

    def run_statements_in_tx(self, statements):
        """Run a list of Cypher statements inside a single write transaction."""
        if not self.driver:
            return False
        try:
            with self.driver.session(database=self.database) as session:
                def tx_func(tx):
                    for stmt in statements:
                        if not stmt or not stmt.strip():
                            continue
                        tx.run(stmt)
                session.execute_write(tx_func)
            return True
        except Exception as e:
            print(f"❌ ERROR during Cypher execution: {e}")
            return False

    def build_graph(self):
        """Clear DB, create schema constraints, ingest nodes and relationships."""
        if not self.driver:
            return

        print("\n--- Phase 1: Building the Golden Path Graph ---")

        # STEP 1: CLEAR DATABASE
        print("  > Clearing database (DETACH DELETE all nodes)...")
        if not self.run_statements_in_tx(["MATCH (n) DETACH DELETE n"]):
            print("❌ Graph construction FAILED at clearing step.")
            return

        # STEP 2: CREATE SCHEMA CONSTRAINTS (idempotent)
        print("  > Creating schema constraints...")
        schema_statements = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Clause) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ci:ClauseInstance) REQUIRE ci.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (k:Concept) REQUIRE k.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (f:Finding) REQUIRE f.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (r:Remediation) REQUIRE r.id IS UNIQUE"
        ]
        if not self.run_statements_in_tx(schema_statements):
            print("❌ Graph construction FAILED at schema step.")
            return
        print("  > Schema setup complete.")

        # STEP 3: INGEST DATA (nodes + relationships)
        print("  > Ingesting minimal data (Clauses, Instances, Findings, Remediations, Concepts)...")

        data_statements = [
            # Frameworks
            "MERGE (f_jci:Framework {name: 'JCI'})",
            "MERGE (f_shcc:Framework {name: 'SHCC'})",

            # JCI parent clause IPSG.3
            """
            MERGE (c_parent:Clause {
                id: 'IPSG.3',
                text: 'The hospital develops and implements a process for reducing the risk and harm of high-alert medications that is uniform throughout the hospital.',
                framework: 'JCI'
            })
            """,

            # JCI child clause IPSG.3.1
            """
            MERGE (c_child:Clause {
                id: 'IPSG.3.1',
                text: 'The hospital identifies in writing its list of look-alike/sound-alike medications.',
                framework: 'JCI'
            })
            """,

            # SHCC clause 14.2.7
            """
            MERGE (c_shcc:Clause {
                id: '14.2.7',
                text: 'The list of medications available in the hospital pharmacy is available to all units',
                framework: 'SHCC'
            })
            """,

            # Concept (bridge)
            "MERGE (k:Concept {name: 'Medication List Availability'})",

            # Current ClauseInstance and Finding (non-compliance)
            """
            MERGE (ci_current:ClauseInstance {
                id: 'CI_7_Demo',
                status: 'Non-Compliance',
                department: 'Adult Emergency',
                audit_date: datetime()
            })
            """,
            """
            MERGE (f_current:Finding {
                id: 'F_CI_7',
                text: 'List of lookalike and sound alike medication was not available in Adult Emergency Department'
            })
            """,

            # Prior finding + remediation
            """
            MERGE (f_past:Finding {
                id: 'F_PAST_42',
                text: 'high-alert alphabetical medication list missing S medications'
            })
            """,
            """
            MERGE (r_past:Remediation {
                id: 'R_PAST_42',
                text: 'updated list retrieved and distributed to all units for printing and display',
                status: 'Implemented'
            })
            """,

            # Relationships: clause -> framework, child -> parent, clause mentions concept, instance -> clause, instance -> finding, finding -> concept, prior finding -> remediation
            "MATCH (c:Clause {id: 'IPSG.3'}), (f:Framework {name: 'JCI'}) MERGE (c)-[:PART_OF]->(f)",
            "MATCH (c:Clause {id: 'IPSG.3.1'}), (f:Framework {name: 'JCI'}) MERGE (c)-[:PART_OF]->(f)",
            "MATCH (c:Clause {id: '14.2.7'}), (f:Framework {name: 'SHCC'}) MERGE (c)-[:PART_OF]->(f)",
            "MATCH (c_child:Clause {id: 'IPSG.3.1'}), (c_parent:Clause {id: 'IPSG.3'}) MERGE (c_child)-[:IS_CHILD_OF]->(c_parent)",
            "MATCH (c:Clause {id: 'IPSG.3.1'}), (k:Concept {name: 'Medication List Availability'}) MERGE (c)-[:MENTIONS {by: 'LLM_Agent_1'}]->(k)",
            "MATCH (c:Clause {id: '14.2.7'}), (k:Concept {name: 'Medication List Availability'}) MERGE (c)-[:MENTIONS {by: 'LLM_Agent_1'}]->(k)",
            "MATCH (ci:ClauseInstance {id: 'CI_7_Demo'}), (c:Clause {id: 'IPSG.3.1'}) MERGE (ci)-[:IS_INSTANCE_OF]->(c)",
            "MATCH (ci:ClauseInstance {id: 'CI_7_Demo'}), (f:Finding {id: 'F_CI_7'}) MERGE (ci)-[:HAS_FINDING]->(f)",
            "MATCH (f:Finding {id: 'F_CI_7'}), (k:Concept {name: 'Medication List Availability'}) MERGE (f)-[:MENTIONS {by: 'LLM_Agent_1'}]->(k)",
            "MATCH (f:Finding {id: 'F_PAST_42'}), (r:Remediation {id: 'R_PAST_42'}) MERGE (f)-[:REQUIRES_REMEDIATION]->(r)",
            "MATCH (f:Finding {id: 'F_PAST_42'}), (k:Concept {name: 'Medication List Availability'}) MERGE (f)-[:MENTIONS {by: 'LLM_Agent_1'}]->(k)"
        ]

        if not self.run_statements_in_tx(data_statements):
            print("❌ Graph construction FAILED at data ingest step.")
            return

        print("✅ Graph construction successful. Minimal graph for Golden Query created.")

    def run_golden_query(self):
        """Runs the Golden Query and prints results."""
        if not self.driver:
            return

        print("\n--- Phase 2: Running the Golden Query ---")

        golden_cypher_query = """
        MATCH (parent:Clause {id: 'IPSG.3'})<-[:IS_CHILD_OF*0..]-(child:Clause)
        MATCH (child)<-[:IS_INSTANCE_OF]-(ci:ClauseInstance {status: 'Non-Compliance'})
        MATCH (ci)-[:HAS_FINDING]->(current_finding:Finding)
        MATCH (current_finding)-[:MENTIONS]->(concept:Concept)
        MATCH (prior_finding:Finding)-[:MENTIONS]->(concept)
        WHERE prior_finding.id <> current_finding.id
        MATCH (prior_finding)-[:REQUIRES_REMEDIATION]->(remediation:Remediation)
        OPTIONAL MATCH (shcc_clause:Clause {framework: 'SHCC'})-[:MENTIONS]->(concept)
        RETURN
            current_finding.text AS FindingText,
            remediation.text AS PriorRemediation,
            shcc_clause.id AS SimilarSHCCClauseID,
            shcc_clause.text AS SimilarSHCCClauseText,
            child.text AS JCIClauseText
        LIMIT 1
        """

        print("Executing Cypher:\n", golden_cypher_query)

        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(golden_cypher_query)
                record = result.single()

                if not record:
                    print("❌ Query returned no results. The graph path was not found.")
                    return

                finding_text = record.get("FindingText")
                prior_remediation = record.get("PriorRemediation")
                shcc_id = record.get("SimilarSHCCClauseID")
                shcc_text = record.get("SimilarSHCCClauseText")
                jci_text = record.get("JCIClauseText")

                print("\n--- Query Result (SUCCESS) ---")
                print("1) Finding text (for IPSG.3 or its child):")
                print(f"   {finding_text!s}\n")

                print("2) Prior remediation (from similar past finding):")
                print(f"   {prior_remediation!s}\n")

                if shcc_id:
                    print("3) Similar SHCC clause found:")
                    print(f"   ID: {shcc_id}")
                    print(f"   Text: {shcc_text!s}\n")
                else:
                    print("3) No similar SHCC clause linked to the same concept was found.\n")

                print("4) JCI clause text (context for LLM):")
                print(f"   {jci_text!s}\n")

                print("LLM Guidance:")
                print("  - LLM can compare JCI vs SHCC clause text on the shared concept ('Medication List Availability')\n"
                      "  - Use the exact texts above to craft an explainable answer and cite the clause IDs.")

        except Exception as e:
            print(f"❌ Query execution FAILED. Error: {e}")

# --- Main execution ---
if __name__ == "__main__":
    builder = GoldenPathBuilder(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    try:
        if builder.driver:
            builder.build_graph()
            builder.run_golden_query()
    finally:
        builder.close()
