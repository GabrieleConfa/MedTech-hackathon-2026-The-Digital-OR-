// -----------------------------------------------------------------------------------------------
// BuiltInCommands.cs  (module: Commands)
//
// What:  The single list of commands that ship with the app.
// Why:   One obvious place to register a new command (see docs/HOW_TO_ADD_A_COMMAND.md), shared by
//        the scene (CommandHost) and the EditMode tests, so both always see the same set.
// Extend: add one line: registry.Register(new MyCommand());
// -----------------------------------------------------------------------------------------------
using DigitalOR.Commands.Handlers;

namespace DigitalOR.Commands
{
    /// <summary>Registers the built-in command handlers.</summary>
    public static class BuiltInCommands
    {
        /// <summary>Adds every built-in command to <paramref name="registry"/>.</summary>
        /// <param name="registry">The registry to fill.</param>
        public static void RegisterAll(CommandRegistry registry)
        {
            // Camera
            registry.Register(new LookAtCommand());
            registry.Register(new FlyToCommand());
            registry.Register(new SaveViewpointCommand());
            // Objects
            registry.Register(new HighlightObjectCommand());
            registry.Register(new GetObjectInfoCommand());
            registry.Register(new ListObjectsCommand());
            // Measurement and scale
            registry.Register(new MeasureDistanceCommand());
            registry.Register(new SetScaleCommand());
            registry.Register(new ShowClearanceCommand());
            registry.Register(new ClearAnnotationsCommand());
            // Accuracy assessment (check lengths)
            registry.Register(new AddCheckLengthCommand());
            registry.Register(new AssessMeasurementsCommand());
            registry.Register(new RemoveCheckLengthCommand());
            // Scene
            registry.Register(new CreateProxyMeshCommand());
            registry.Register(new LoadSplatCommand());
            registry.Register(new SetMinOpacityCommand());
            registry.Register(new SetHighlightCommand());
        }
    }
}
