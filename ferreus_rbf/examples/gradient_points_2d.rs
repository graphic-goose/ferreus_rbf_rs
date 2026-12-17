use faer::Mat;
use ferreus_rbf::generate_random_points;
use ferreus_rbf::{
    RBFInterpolator, create_evaluation_grid,
    interpolant_config::{InterpolantSettings, RBFKernelType},
};
use std::f64::consts::PI;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Define some random values at random points in [0, 1]^2
    let points = generate_random_points(10, 2, Some(42));
    let point_values = generate_random_points(10, 1, Some(43));

    // Define some random gradients at separate random points
    let gradient_points = generate_random_points(8, 2, Some(44));
    let angles = 2.0 * PI * generate_random_points(8, 1, Some(45));
    let gradients = Mat::from_fn(8, 2, |i, j| {
        5.0 * [angles[(i, 0)].cos(), angles[(i, 0)].sin()][j]
    });

    // Select the cubic RBF kernel, the only one that supports gradient points
    let interpolant_settings = InterpolantSettings::builder(RBFKernelType::Cubic).build();

    // Setup and solve the RBF without the gradient points
    let without_gradients =
        RBFInterpolator::builder(points.clone(), point_values.clone(), interpolant_settings)
            .build();

    // Setup and solve the RBF with the gradient points
    let with_gradients =
        RBFInterpolator::builder(points.clone(), point_values.clone(), interpolant_settings)
            .gradient_points(gradient_points.clone(), gradients.clone())
            .build();

    // Build a 2D grid of target points in [0, 1]^2 to evaluate the RBFs at
    let n = 100;
    let target_points = create_evaluation_grid(&[(0.0, 1.0), (0.0, 1.0)], &[n, n]);

    // Evaluate both RBFs at the target points
    let _z_without = without_gradients.evaluate(target_points.as_ref());
    let _z_with = with_gradients.evaluate(target_points.as_ref());

    Ok(())
}
