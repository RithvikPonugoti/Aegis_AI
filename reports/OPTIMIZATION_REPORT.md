# AEGIS AI - Emergency Response Optimization

## Objective

Simulate resource allocation under limited emergency supply.

## Synthetic Scenario

- Supply centers: 5
- Affected zones: 10
- Available supply: 4,500 units
- Total demand: 6,000 units

## Optimization Method

Google OR-Tools mixed-integer optimization.

The first objective minimizes priority-weighted unmet demand.
The second minimizes transportation unit-kilometres while
preserving the optimal first-stage objective.

## Results

- Allocated supplies: 4,500
- Demand coverage: 75.00%
- Unmet demand: 1,500
- Weighted shortage reduction versus greedy: 19.57%
- Validation: 12/12

## Limitations

- All supply capacities, affected zones, demand values and
  priorities are synthetic.
- Locations are illustrative, not verified emergency facilities.
- Distances are straight-line spherical distances.
- Map lines are allocation connections, not navigable routes.
- Road closures, traffic, travel times and infrastructure
  damage are not represented.
- Priority weights are illustrative assumptions.
- Machine learning scores are not used as estimates of casualties
  or actual emergency resource demand.
- The engine is not validated for real-world emergency deployment.

## Interactive Map

[Emergency response simulation](figures/optimization/emergency_response_map.html)

## Visualizations

![01_resource_allocation](figures/optimization/01_resource_allocation.png)

![02_optimization_comparison](figures/optimization/02_optimization_comparison.png)

![03_supply_utilization](figures/optimization/03_supply_utilization.png)

![04_scenario_sensitivity](figures/optimization/04_scenario_sensitivity.png)

![05_allocation_matrix](figures/optimization/05_allocation_matrix.png)

