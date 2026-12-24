"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { toast } from "sonner";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { labelsApi } from "@/lib/api";
import { queryClient } from "@/lib/queryClient";

const plural = (n: number) => `${n} label${n === 1 ? "" : "s"}`;

/** Every label ever named, per class, with corrections for earlier runs. */
export function KeptLabels({ classListId }: { classListId: string }) {
  const [editing, setEditing] = useState<{ from: string; to: string } | null>(null);
  const [forgetting, setForgetting] = useState<string | null>(null);
  const { data } = useQuery({ queryKey: ["labels"], queryFn: labelsApi.list });

  const refresh = () => {
    for (const key of ["labels", "clusters", "attention"]) queryClient.invalidateQueries({ queryKey: [key] });
  };
  const rename = useMutation({
    mutationFn: (e: { from: string; to: string }) => labelsApi.rename(e.from, e.to.trim()),
    onSuccess: (r, e) => {
      toast.success(`Renamed ${plural(r.changed)} to ${e.to.trim()}`);
      setEditing(null);
    },
    onError: (e: Error) => toast.error(e.message),
    onSettled: refresh,
  });
  const forget = useMutation({
    mutationFn: labelsApi.forget,
    onSuccess: (r, name) => toast.success(`Removed ${plural(r.changed)} of ${name}`),
    onError: (e: Error) => toast.error(e.message),
    onSettled: () => {
      setForgetting(null);
      refresh();
    },
  });

  const classes = Object.entries(data?.classes ?? {});
  if (!data || classes.length === 0) return null;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Kept labels</CardTitle>
        <CardDescription>
          Every cluster you name is saved permanently and used in each fine-tune. A new class joins once it has{" "}
          {data.needed_per_new_class} labels.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Class</TableHead>
              <TableHead className="text-right">Labels</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="text-right">Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {classes.map(([name, count]) => {
              const isEditing = editing?.from === name;
              const fresh = data.new_since_last_fine_tune[name];
              return (
                <TableRow key={name}>
                  <TableCell className="font-medium">
                    {isEditing ? (
                      <form
                        className="flex items-center gap-2"
                        onSubmit={(e) => {
                          e.preventDefault();
                          rename.mutate(editing);
                        }}
                      >
                        <Input
                          autoFocus
                          aria-label={`New name for ${name}`}
                          list={classListId}
                          className="h-8 w-44"
                          value={editing.to}
                          onChange={(e) => setEditing({ from: name, to: e.target.value })}
                          onKeyDown={(e) => e.key === "Escape" && setEditing(null)}
                        />
                        <Button size="sm" type="submit" disabled={rename.isPending || !editing.to.trim() || editing.to.trim() === name}>
                          Save
                        </Button>
                        <Button size="sm" type="button" variant="ghost" onClick={() => setEditing(null)}>
                          Cancel
                        </Button>
                      </form>
                    ) : (
                      name
                    )}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{count}</TableCell>
                  <TableCell>
                    <div className="flex flex-wrap gap-1.5">
                      {name in data.waiting ? (
                        <Badge variant="outline">
                          Collecting, {count} of {data.needed_per_new_class}
                        </Badge>
                      ) : data.known_classes.includes(name) ? (
                        <Badge variant="secondary">Known to the model</Badge>
                      ) : (
                        <Badge>Ready to train</Badge>
                      )}
                      {fresh ? <Badge variant="outline">{fresh} new since the last fine-tune</Badge> : null}
                    </div>
                  </TableCell>
                  <TableCell className="text-right">
                    {data.earlier[name] ? (
                      !isEditing && (
                        <>
                          <Button size="sm" variant="ghost" onClick={() => setEditing({ from: name, to: name })}>
                            Rename
                          </Button>
                          <Button size="sm" variant="ghost" className="text-destructive" onClick={() => setForgetting(name)}>
                            Forget
                          </Button>
                        </>
                      )
                    ) : (
                      <span className="text-xs text-muted-foreground">Rename on its cluster above</span>
                    )}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </CardContent>

      <AlertDialog open={forgetting !== null} onOpenChange={(open) => !open && setForgetting(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Forget {forgetting}?</AlertDialogTitle>
            <AlertDialogDescription>
              {plural(data.earlier[forgetting ?? ""] ?? 0)} from earlier runs will no longer be used in fine-tunes. This
              can&apos;t be undone. A model that already learned this class keeps it.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
              disabled={forget.isPending}
              onClick={() => forgetting && forget.mutate(forgetting)}
            >
              Forget labels
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Card>
  );
}
